"""Shared helpers for the MLP-width pruning experiment.

Everything here reuses StreamVLN's own training input path (VLNActionDataset + collate_fn with the
qwen_1_5 template) so calibration, teacher caching and healing see exactly what training saw:
32-frame windows, 8 memory frames, 4 future actions per turn, augmentation off.
"""
import os
import sys
import random
import types

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO, os.path.join(REPO, "streamvln")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Inputs and outputs. Every path can be overridden with an environment variable.
DATA_ROOT = os.environ.get("EDGEVLN_DATA", f"{REPO}/data")
BF16_MODEL = os.environ.get("EDGEVLN_MODEL", f"{REPO}/checkpoints/streamvln")
PRUNED_DIR = os.environ.get("EDGEVLN_PRUNED", f"{REPO}/checkpoints/pruned")
OUT_DIR = os.environ.get("EDGEVLN_OUT", f"{REPO}/outputs/pruning")
TRAJ = f"{DATA_ROOT}/trajectory_data"
RESULTS_DIR = LOG_DIR = OUT_DIR
os.makedirs(OUT_DIR, exist_ok=True)

ORIG_WIDTH = 18944
# Largest multiple of 128 whose BF16 checkpoint fits under each quantized model's size
# (size = 4,654,280,768 B + W * 602,112 B).
TARGETS = {
    "int8": {"width": 9472, "size_gb": 10.36},
    "iq4nl": {"width": 5376, "size_gb": 7.94},
    "int4": {"width": 4992, "size_gb": 7.68},
    "int2": {"width": 2944, "size_gb": 6.44},
}

NUM_FRAMES, NUM_HISTORY, NUM_FUTURE_STEPS = 32, 8, 4
MODEL_MAX_LENGTH = 32768


def set_conversation_template():
    from llava import conversation as conversation_lib
    conversation_lib.default_conversation = conversation_lib.conv_templates["qwen_1_5"]


def load_tokenizer(model_path):
    import transformers
    return transformers.AutoTokenizer.from_pretrained(
        model_path, model_max_length=MODEL_MAX_LENGTH, padding_side="right")


def load_model(model_path, device="cuda:0", dtype=torch.bfloat16):
    import transformers
    from model.stream_video_vln import StreamVLNForCausalLM
    config = transformers.AutoConfig.from_pretrained(model_path)
    model = StreamVLNForCausalLM.from_pretrained(
        model_path, attn_implementation="flash_attention_2", torch_dtype=dtype,
        config=config, low_cpu_mem_usage=False)
    model.model.num_history = NUM_HISTORY
    model.to(device)
    return model


def make_dataset(split_dir, tokenizer):
    """VLNActionDataset over one split folder (must contain annotations.json + images/)."""
    from dataset.vln_action_dataset import VLNActionDataset
    set_conversation_template()
    data_args = types.SimpleNamespace(
        image_size=384, transform_train=None, num_frames=NUM_FRAMES, num_history=NUM_HISTORY,
        num_future_steps=NUM_FUTURE_STEPS, remove_init_turns=False, video_folder=split_dir)
    return VLNActionDataset(tokenizer=tokenizer, data_args=data_args, task_id=0)


def frozen_path(split):
    return f"{TRAJ}/R2R_{split}_frozen.pt"


class FrozenSplit(torch.utils.data.Dataset):
    """Token ids/labels fixed once (the dataset draws prompt wording with random.choice), images
    re-read from disk each time (deterministic: augmentation is off). Teacher cache, healing and
    evaluation all index the same samples, so token positions line up exactly."""

    def __init__(self, split, tokenizer):
        blob = torch.load(frozen_path(split))
        self.samples = blob["samples"]
        self.ds = make_dataset(blob["split_dir"], tokenizer)
        assert len(self.ds) == blob["num_dataset_items"], "split changed since it was frozen"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, k):
        s = self.samples[k]
        _, _, images, time_ids, task = self.ds[s["ds_index"]]
        assert torch.equal(time_ids, s["time_ids"])
        return s["input_ids"], s["labels"], images, time_ids, task


def collate(tokenizer):
    from dataset.vln_action_dataset import collate_fn
    return lambda batch: collate_fn(batch, tokenizer)


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    out["images"] = out["images"].to(torch.bfloat16)
    return out


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    import numpy as np
    np.random.seed(seed)


def dir_size_bytes(path, suffix=".safetensors"):
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(suffix))
