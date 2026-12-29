#!/usr/bin/env python3
"""Download and cache OathWard's offline neural weights into gitignored `models/`.

All weights are strictly local/air-gapped once cached:
  1. `models/whisper_tiny/`      — Faster-Whisper tiny (CTranslate2 INT8, EN/HI/KN ASR + word timestamps)
  2. `models/multilang_pii_ner/` — XLM-RoBERTa Multilingual PII NER (INT8 ONNX + HuggingFace fast tokenizer)
  3. `models/ocr_indic/`         — PaddleOCR PP-OCRv3 Devanagari (Hindi) & Kannada ONNX recognition models + dicts
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.relative_to(REPO_ROOT)} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
        return
    print(f"  [fetch]  {dest.relative_to(REPO_ROOT)} <- {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "OathWard-ModelFetcher/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"  [ok]     {dest.relative_to(REPO_ROOT)} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")


def download_whisper_tiny() -> Path:
    target = MODELS_DIR / "whisper_tiny"
    base = "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main"
    for fname in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
        _download_file(f"{base}/{fname}", target / fname)
    return target


def download_multilang_pii_ner() -> Path:
    target = MODELS_DIR / "multilang_pii_ner"
    base = "https://huggingface.co/onnx-community/multilang-pii-ner-ONNX/resolve/main"
    _download_file(f"{base}/config.json", target / "config.json")
    _download_file(f"{base}/tokenizer.json", target / "tokenizer.json")
    _download_file(f"{base}/onnx/model_int8.onnx", target / "model_int8.onnx")
    return target


def download_indic_ocr() -> Path:
    target = MODELS_DIR / "ocr_indic"
    # 1. Devanagari (Hindi) PP-OCRv3 ONNX + dict
    hi_base = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/hindi"
    _download_file(f"{hi_base}/rec.onnx", target / "devanagari_rec.onnx")
    _download_file(f"{hi_base}/dict.txt", target / "devanagari_dict.txt")

    # 2. Kannada PP-OCRv3 ONNX + dict extracted from official inference.yml
    kn_base = "https://huggingface.co/tobiichioriguchi/ka_PP-OCRv3_mobile_rec_onnx/resolve/main"
    _download_file(f"{kn_base}/inference.onnx", target / "kannada_rec.onnx")
    yml_path = target / "kannada_inference.yml"
    _download_file(f"{kn_base}/inference.yml", yml_path)

    kn_dict_path = target / "kannada_dict.txt"
    if not kn_dict_path.is_file() or kn_dict_path.stat().st_size == 0:
        cfg = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
        chars: list[Any] = (cfg.get("PostProcess") or {}).get("character_dict") or []
        lines = [str(ch) for ch in chars if ch is not None]
        kn_dict_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  [ok]     {kn_dict_path.relative_to(REPO_ROOT)} ({len(lines)} chars)")
    return target


def main() -> int:
    print("Downloading OathWard offline neural weights into models/ (gitignored)...")
    download_indic_ocr()
    download_whisper_tiny()
    download_multilang_pii_ner()
    manifest = {
        "whisper_tiny": (MODELS_DIR / "whisper_tiny" / "model.bin").is_file(),
        "multilang_pii_ner_int8": (MODELS_DIR / "multilang_pii_ner" / "model_int8.onnx").is_file(),
        "ocr_devanagari": (MODELS_DIR / "ocr_indic" / "devanagari_rec.onnx").is_file(),
        "ocr_kannada": (MODELS_DIR / "ocr_indic" / "kannada_rec.onnx").is_file(),
    }
    (MODELS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Model cache ready:", json.dumps(manifest))
    return 0 if all(manifest.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
