"""Write a quantized checkpoint to disk (INT8 with bitsandbytes, INT4/INT2 with HQQ).

    python quantization/export.py --model_path checkpoints/streamvln --quant int4 --out checkpoints/streamvln-int4

NF4 is quantized when it is loaded, so it needs no export. IQ4_NL uses a GGUF file made with llama.cpp
(see the `deployment` branch).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quantization.loader import load_streamvln  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--quant", choices=["int8", "int4", "int2"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, tok = load_streamvln(a.model_path, a.quant)
    os.makedirs(a.out, exist_ok=True)
    if a.quant == "int8":
        model.save_pretrained(a.out, safe_serialization=True)
    else:
        from hqq.models.hf.base import AutoHQQHFModel
        AutoHQQHFModel.save_quantized(model, a.out)
        model.config.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.out) for f in fs)
    print(f"wrote {a.out} ({size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
