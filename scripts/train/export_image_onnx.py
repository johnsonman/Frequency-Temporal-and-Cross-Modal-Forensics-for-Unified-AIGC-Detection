import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
"""Export ImageDetectorViT (DeiT-Small) to ONNX, quantise to INT8 and verify parity.

Outputs (committed for the GitHub Pages demo):
  docs/model/deit_aigc_int8.onnx
  docs/model/deit_aigc_meta.json
"""
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFile

from train import ImageDetectorViT

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "checkpoints" / "image_robust.pt"
OUT_DIR = ROOT / "docs" / "model"
INT8 = OUT_DIR / "deit_aigc_int8.onnx"
META = OUT_DIR / "deit_aigc_meta.json"
TEST_DIR = ROOT / "test" / "image"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess(path):
    img = Image.open(path).convert("RGB")
    img = T.Resize((224, 224))(img)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ImageDetectorViT(num_classes=2, pretrained=False)
    model.load_state_dict(meta["model_state"])
    model.eval()
    print(f"checkpoint: {CKPT.name} epoch={meta.get('epoch')} val_acc={meta.get('val_acc')}")

    files = sorted(p for p in TEST_DIR.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit("no test images found")
    print(f"test images: {len(files)}")

    tmp = Path(tempfile.mkdtemp(prefix="aigc_onnx_"))
    fp32 = tmp / "deit_aigc_fp32.onnx"

    dummy = torch.zeros(1, 3, 224, 224)
    t0 = time.time()
    with torch.inference_mode():
        torch.onnx.export(
            model, dummy, str(fp32), opset_version=17, dynamo=False,
            input_names=["input"], output_names=["logits"],
            do_constant_folding=True,
        )
    print(f"exported fp32 onnx: {fp32.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s")

    from onnxruntime.quantization import quantize_dynamic, QuantType
    t0 = time.time()
    # onnxruntime-web has no ConvInteger kernel, so only weight-bearing MatMul
    # ops are quantised; the patch-embedding convolution stays FP32.
    quantize_dynamic(
        str(fp32), str(INT8), weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )
    print(f"quantised int8: {INT8.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s")

    import onnxruntime as ort
    so32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    so8 = ort.InferenceSession(str(INT8), providers=["CPUExecutionProvider"])

    rows = []
    for p in files:
        x = preprocess(p)
        with torch.inference_mode():
            tp = torch.softmax(model(torch.from_numpy(x)), 1)[0].numpy()
        p32 = so32.run(None, {"input": x})[0][0]
        p8 = so8.run(None, {"input": x})[0][0]
        p32 = np.exp(p32 - p32.max()) / np.exp(p32 - p32.max()).sum()
        p8 = np.exp(p8 - p8.max()) / np.exp(p8 - p8.max()).sum()
        rows.append({
            "file": p.name,
            "torch": tp.tolist(),
            "fp32": p32.tolist(),
            "int8": p8.tolist(),
        })

    t = np.array([r["torch"] for r in rows])
    a = np.array([r["fp32"] for r in rows])
    b = np.array([r["int8"] for r in rows])
    fp32_diff = float(np.abs(t - a).max())
    int8_diff = float(np.abs(t - b).max())
    agree = float((t.argmax(1) == b.argmax(1)).mean())
    print(f"max |torch-fp32| = {fp32_diff:.5f}")
    print(f"max |torch-int8| = {int8_diff:.5f}   argmax agreement = {agree*100:.1f}%")

    sample = [r for r in rows[:5]]
    ref = tmp / "reference.json"
    ref.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    print("reference sample written to", ref)

    payload = {
        "model": "ImageDetectorViT (timm deit_small_patch16_224)",
        "checkpoint": CKPT.name,
        "checkpoint_epoch": meta.get("epoch"),
        "checkpoint_val_acc": meta.get("val_acc"),
        "input": {"size": 224, "layout": "NCHW", "color": "RGB",
                  "normalisation": "x/127.5 - 1  (mean=std=0.5)",
                  "resize": "stretch to 224x224"},
        "classes": ["real", "ai"],
        "file_bytes": INT8.stat().st_size,
        "parity": {"max_abs_diff_fp32": round(fp32_diff, 6),
                   "max_abs_diff_int8": round(int8_diff, 6),
                   "argmax_agreement_int8": round(agree, 4),
                   "tested_images": len(files)},
        "exported_at": time.strftime("%Y-%m-%d"),
    }
    META.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("meta written to", META)
    print("TMP_DIR", tmp)


if __name__ == "__main__":
    main()
