"""Prepare held-out Imagenette2-160 test image list for benchmarking and Studio samples."""

from __future__ import annotations

import hashlib
import json
import random
import tarfile
import urllib.request
from pathlib import Path
from typing import List

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with (PROJECT_ROOT / "config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_and_extract(url: str, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = raw_dir / "imagenette2-160"
    if extracted_dir.exists() and any(extracted_dir.rglob("*.JPEG")):
        return extracted_dir

    tgz_path = raw_dir / "imagenette2-160.tgz"
    print(f"Downloading {url} -> {tgz_path} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tgz_path.open("wb") as out:
        out.write(resp.read())

    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=raw_dir)
    if tgz_path.exists():
        tgz_path.unlink()
    return extracted_dir


def verify_and_deduplicate(image_paths: List[Path]) -> List[Path]:
    valid: List[Path] = []
    seen = set()
    for p in image_paths:
        try:
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if md5 in seen:
                continue
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                if min(im.size) < 96:
                    continue
            seen.add(md5)
            valid.append(p)
        except Exception:
            continue
    return valid


def main() -> None:
    cfg = load_config()
    data_cfg = cfg["data"]
    seed = int(data_cfg.get("seed", 42))
    rng = random.Random(seed)

    raw_dir = PROJECT_ROOT / data_cfg["raw_dir"]
    splits_dir = PROJECT_ROOT / data_cfg["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = download_and_extract(data_cfg["dataset_url"], raw_dir)
    val_candidates = sorted((dataset_dir / "val").rglob("*.JPEG"))
    valid = verify_and_deduplicate(val_candidates)
    rng.shuffle(valid)

    test_split = [str(p.relative_to(PROJECT_ROOT)) for p in valid[:300]]
    (splits_dir / "test.json").write_text(json.dumps(test_split, indent=2), encoding="utf-8")
    (splits_dir / "split_summary.json").write_text(
        json.dumps({"dataset": data_cfg["dataset_name"], "seed": seed, "test_count": len(test_split)}, indent=2),
        encoding="utf-8",
    )
    print(f"Prepared {len(test_split)} verified test images.")


if __name__ == "__main__":
    main()
