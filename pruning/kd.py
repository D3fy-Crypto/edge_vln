"""Shared forward for teacher caching, healing and heal-val evaluation.

supervised_logits() runs StreamVLN's own multimodal splice (prepare_inputs_labels_for_multimodal),
the decoder, and lm_head **only at supervised positions** (shifted labels != -100, i.e. exactly
the positions the training CE loss uses). Teacher and student call the same function on the same
frozen sample, so position k means the same token for both.
"""
import torch
import torch.nn.functional as F

IGNORE = -100
TOPK = 64


def base_lm(model):
    """Unwrap peft so we can reach StreamVLNForCausalLM's methods (LoRA layers stay injected)."""
    # PeftModel forwards unknown attributes to the wrapped model, so hasattr() checks are misleading;
    # get_base_model() returns the StreamVLNForCausalLM with LoRA layers injected in place.
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def supervised_logits(model, b):
    lm = base_lm(model)
    _, position_ids, attention_mask, _, inputs_embeds, labels = lm.prepare_inputs_labels_for_multimodal(
        b["input_ids"], None, b["attention_mask"], None, b["labels"], b["images"], None,
        None, None, None, b["time_ids"], b["task_type"])
    out = lm.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                   position_ids=position_ids, use_cache=False)
    h = out[0][:, :-1]                         # predict token t+1 from position t
    tgt = labels[:, 1:]
    mask = tgt != IGNORE
    logits = lm.lm_head(h[mask]).float()       # [n_pos, vocab]
    return logits, tgt[mask]


def topk_pack(logits, k=TOPK):
    lp = F.log_softmax(logits, dim=-1)
    v, i = lp.topk(k, dim=-1)
    return {"ids": i.to(torch.int32).cpu(), "logp": v.to(torch.float16).cpu()}


def kd_loss(student_logits, teacher, eps=1e-6):
    """KL(teacher || student) over the teacher's top-K tokens plus one tail bucket."""
    ids = teacher["ids"].long().to(student_logits.device)
    p_lp = teacher["logp"].float().to(student_logits.device)               # [n, K]
    s_lp_all = F.log_softmax(student_logits, dim=-1)
    q_lp = s_lp_all.gather(1, ids)                                          # [n, K]
    p = p_lp.exp()
    p_tail = (1 - p.sum(-1)).clamp_min(eps)
    q_tail = (1 - q_lp.exp().sum(-1)).clamp_min(eps)
    kl = (p * (p_lp - q_lp)).sum(-1) + p_tail * (p_tail.log() - q_tail.log())
    return kl.mean()


def action_token_ids(tok):
    ids = {}
    for name, s in {"STOP": "STOP", "fwd": "↑", "left": "←", "right": "→"}.items():
        t = tok(s, add_special_tokens=False).input_ids
        ids[name] = t[0]
    return ids
