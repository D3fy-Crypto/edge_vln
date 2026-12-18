"""Load StreamVLN at full precision or with post-training quantization.

Only the 84 feed-forward (MLP) linears of the Qwen2 decoder are quantized. Attention, embeddings, the
LM head, the projector and the SigLIP vision tower stay in BF16.

    model, tokenizer = load_streamvln("checkpoints/streamvln", quant="nf4")
"""
import os
import sys

import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO, os.path.join(REPO, "streamvln")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FORMATS = ("none", "int8", "nf4", "int4", "int2", "iq4nl")
KEEP_BF16 = ["vision_tower", "mm_projector", "lm_head", "embed_tokens", "self_attn"]
N_TARGETS = 84                                          # 28 layers x (gate, up, down)


def is_target(name):
    return name.startswith("model.layers.") and ".mlp." in name


def wrap_hqq(model, nbits, device):
    """Replace each target linear with an HQQ layer. Done by hand because the transformers HqqConfig
    ignores skip lists for this custom model class."""
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
    cfg = BaseQuantizeConfig(nbits=nbits, group_size=64, quant_zero=False, quant_scale=False, axis=0)
    n = 0
    for name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and is_target(f"{name}.{child_name}"):
                setattr(parent, child_name, HQQLinear(child, cfg, compute_dtype=torch.bfloat16,
                                                      device=device, del_orig=True))
                n += 1
    assert n == N_TARGETS, f"wrapped {n} layers, expected {N_TARGETS}"


@torch.no_grad()
def bake_iq4nl(model):
    """Overwrite each target weight with its IQ4_NL round trip (memory use stays that of BF16)."""
    from quantization.iq4nl import iq4nl_quant_dequant
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and is_target(name):
            mod.weight.data.copy_(iq4nl_quant_dequant(mod.weight.data).to(mod.weight.dtype))
            n += 1
    assert n == N_TARGETS, f"converted {n} layers, expected {N_TARGETS}"


def load_streamvln(model_path, quant="none", device=0, attn="sdpa", num_history=8):
    import transformers
    from model.stream_video_vln import StreamVLNForCausalLM
    assert quant in FORMATS, quant
    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    cfg = transformers.AutoConfig.from_pretrained(model_path)
    kw = dict(attn_implementation=attn, torch_dtype=torch.bfloat16, config=cfg)
    if quant in ("nf4", "int8"):
        if quant == "nf4":
            q = transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=KEEP_BF16)
        else:
            q = transformers.BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=KEEP_BF16)
        model = StreamVLNForCausalLM.from_pretrained(model_path, quantization_config=q,
                                                     device_map={"": device}, **kw)
    else:
        dev = f"cuda:{device}"
        model = StreamVLNForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=False, **kw).to(dev)
        if quant in ("int4", "int2"):
            wrap_hqq(model, 4 if quant == "int4" else 2, dev)
        elif quant == "iq4nl":
            bake_iq4nl(model)
        torch.cuda.empty_cache()
    model.model.num_history = num_history
    model.requires_grad_(False)
    return model.eval(), tok
