#!/usr/bin/env python3
"""Maintainer-only: export + quantize the ONNX models and write checksums (never shipped).

Requires: torch torchvision open_clip_torch transformers onnx onnxruntime (see spec §2.3, Step 4.1).
Usage: python tools/export_models.py OUT_DIR [--only fast|siglip-b16|mobileclip2-s2] [--frames DIR]
Prints the acceptance table and exits non-zero if any gate fails; then fills sha256/mb in models.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

MANIFEST = Path(__file__).resolve().parent.parent / "skills/video-sense/scripts/models.json"
GATES = {"fp_vs_torch": 0.999, "text_int8": 0.99, "mnv3s_int8": 0.98}


def cos(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return float((a * b).sum(-1).min())


def inline(path: Path) -> None:
    """torch.onnx may write weights to <name>.data; ship single-file models instead."""
    import onnx
    m = onnx.load(str(path))
    onnx.save_model(m, str(path), save_as_external_data=False)
    Path(str(path) + ".data").unlink(missing_ok=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def export_fast(out: Path, calib_dir: Path | None):
    import torch, torchvision
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static
    import onnxruntime as ort

    m = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
    net = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten())
    x = torch.randn(4, 3, 224, 224)
    fp = out / "mnv3s_fp32.onnx"
    torch.onnx.export(net, x, str(fp), opset_version=17, input_names=["input"], output_names=["emb"], dynamic_axes={"input": {0: "b"}, "emb": {0: "b"}})
    inline(fp)
    sess = ort.InferenceSession(str(fp), providers=["CPUExecutionProvider"])
    gate = cos(sess.run(None, {"input": x.numpy()})[0], net(x).detach().numpy())

    class Reader(CalibrationDataReader):
        def __init__(self):
            from PIL import Image
            sys.path.insert(0, str(MANIFEST.parent))
            from blocks.models import preprocess
            files = sorted(calib_dir.glob("*.jpg"))[:200] if calib_dir else []
            self.it = iter([{"input": preprocess(str(f), {"input": 224, "norm": "imagenet"})[None]} for f in files])

        def get_next(self):
            return next(self.it, None)

    q = out / "mnv3s_int8.onnx"
    quantize_static(str(fp), str(q), Reader(), quant_format=QuantFormat.QDQ, per_channel=True)
    def bench(path):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        b = np.random.randn(32, 3, 224, 224).astype(np.float32)
        s.run(None, {"input": b}); t = time.time(); s.run(None, {"input": b})
        return (time.time() - t) / 32 * 1000
    lat_fp, lat_q = bench(fp), bench(q)
    qcos = cos(ort.InferenceSession(str(q), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0], net(x).detach().numpy())
    # Ship fp32 unless int8 passes its gate AND is faster (spec 4.1); the manifest names the shipped file.
    print(f"fast: int8 cos={qcos:.4f} {lat_q:.2f} ms/frame vs fp32 {lat_fp:.2f} ms/frame -> shipping "
          + ("int8" if qcos >= GATES["mnv3s_int8"] and lat_q <= lat_fp else "fp32"))
    if qcos >= GATES["mnv3s_int8"] and lat_q <= lat_fp:
        (out / "mnv3s_fast.onnx").write_bytes(q.read_bytes())
    else:
        (out / "mnv3s_fast.onnx").write_bytes(fp.read_bytes())
    rows = [("fast fp vs torch", gate, GATES["fp_vs_torch"])]
    return rows, {}, {"fast_ms": min(lat_fp, lat_q)}


def write_siglip_tokenizer(tok, path: Path) -> None:
    """SigLIP ships a slow sentencepiece tokenizer; rebuild it as tokenizers JSON (canonicalise, metaspace, append </s>)."""
    from sentencepiece import sentencepiece_model_pb2 as pb
    from tokenizers import Regex, Tokenizer, models, normalizers, processors
    m = pb.ModelProto()
    m.ParseFromString(Path(tok.vocab_file).read_bytes())
    k = Tokenizer(models.Unigram([(p.piece, p.score) for p in m.pieces], m.trainer_spec.unk_id, True))
    k.normalizer = normalizers.Sequence([
        normalizers.Replace(Regex(r"[!-/:-@\[-`{-~]"), ""), normalizers.Lowercase(), normalizers.Replace(Regex(r"\s+"), " "),
        normalizers.Strip(), normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    k.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    k.save(str(path))


def export_siglip(out: Path):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    name = "google/siglip-base-patch16-224"
    model = AutoModel.from_pretrained(name).eval()
    tok = AutoTokenizer.from_pretrained(name)
    write_siglip_tokenizer(tok, out / "siglip_tokenizer.json")
    class V(torch.nn.Module):
        def forward(self, pixel_values):
            return model.vision_model(pixel_values=pixel_values).pooler_output
    class T(torch.nn.Module):
        def forward(self, input_ids):
            return model.text_model(input_ids=input_ids).pooler_output
    x = torch.randn(2, 3, 224, 224)
    ids = tok(["red error dialog", "a cup"], padding="max_length", max_length=64, return_tensors="pt")["input_ids"]
    v32, t32 = out / "siglip_v32.onnx", out / "siglip_t32.onnx"
    torch.onnx.export(V().eval(), x, str(v32), opset_version=17, input_names=["pixel_values"], output_names=["emb"], dynamic_axes={"pixel_values": {0: "b"}})
    torch.onnx.export(T().eval(), ids, str(t32), opset_version=17, input_names=["input_ids"], output_names=["emb"], dynamic_axes={"input_ids": {0: "b"}})
    import onnx
    from onnxconverter_common import float16
    inline(v32)
    inline(t32)
    onnx.save(float16.convert_float_to_float16(onnx.load(str(v32))), str(out / "siglip_b16_vision_fp16.onnx"))
    # dynamic int8 on the SigLIP text tower misses the 0.99 gate (measured 0.88), so the text tower ships as fp16.
    onnx.save(float16.convert_float_to_float16(onnx.load(str(t32)), keep_io_types=True), str(out / "siglip_b16_text_fp16.onnx"))
    quantize_dynamic(str(t32), str(out / "siglip_b16_text_int8.onnx"), weight_type=QuantType.QInt8, per_channel=True)
    from tokenizers import Tokenizer
    fast = Tokenizer.from_file(str(out / "siglip_tokenizer.json"))
    fast.enable_padding(length=64, pad_id=1, pad_token="</s>")
    probes = ["red error dialog", "A hand picking up a cup", "ERROR 502 - Payment failed!"]
    ref = tok(probes, padding="max_length", max_length=64)["input_ids"]
    assert [e.ids for e in fast.encode_batch(probes)] == ref, "tokenizer.json does not reproduce SiglipTokenizer"
    tv = model.vision_model(pixel_values=x).pooler_output.detach().numpy()
    tt = model.text_model(input_ids=ids).pooler_output.detach().numpy()
    ov = ort.InferenceSession(str(v32), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": x.numpy()})[0]
    ot = ort.InferenceSession(str(t32), providers=["CPUExecutionProvider"]).run(None, {"input_ids": ids.numpy()})[0]
    qt = ort.InferenceSession(str(out / "siglip_b16_text_fp16.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input_ids": ids.numpy()})[0]
    return [("siglip vision fp vs torch", cos(ov, tv), GATES["fp_vs_torch"]), ("siglip text fp vs torch", cos(ot, tt), GATES["fp_vs_torch"]),
            ("siglip text fp16 vs fp32", cos(qt, ot), GATES["text_int8"])], {}, {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", choices=["fast", "siglip-b16"], default=None)
    ap.add_argument("--frames", type=Path, default=None, help="directory of JPEGs for int8 calibration")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.only in (None, "fast"):
        rows += export_fast(a.out, a.frames)[0]
    if a.only in (None, "siglip-b16"):
        rows += export_siglip(a.out)[0]
    ok = True
    for name, val, thr in rows:
        flag = "PASS" if val >= thr else "FAIL"
        ok &= val >= thr
        print(f"{flag}  {name:32s} {val:.4f} (>= {thr})")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for spec in manifest.values():
        if isinstance(spec, dict) and "files" in spec:
            for f in spec["files"].values():
                p = a.out / f["name"]
                if p.exists():
                    f["sha256"], f["mb"] = sha(p), max(1, round(p.stat().st_size / 1e6))
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("models.json updated; upload the files in", a.out, "to the GitHub release models-v1")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
