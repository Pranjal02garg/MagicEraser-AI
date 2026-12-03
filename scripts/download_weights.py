"""Download the pretrained Big-LaMa TorchScript checkpoint (196 MB)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "big-lama.pt"
BIG_LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def main() -> None:
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CKPT_PATH.exists() and CKPT_PATH.stat().st_size > 150_000_000:
        print(f"Checkpoint already exists: {CKPT_PATH}")
        return

    print(f"Downloading big-lama.pt -> {CKPT_PATH} ...")
    req = urllib.request.Request(BIG_LAMA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, CKPT_PATH.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    print(f"Done ({CKPT_PATH.stat().st_size / (1024 * 1024):.1f} MB).")


if __name__ == "__main__":
    main()
