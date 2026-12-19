#!/usr/bin/env python3
"""Download external model weights required by AutoLabel-Pro.

Weights are intentionally NOT committed to git (see docs/WEIGHTS_AND_DATA.md).
By default every file is placed in the repository root, matching the default
`weights:` entries in `configs/*.yaml`.

Usage:
    python scripts/fetch_weights.py
    python scripts/fetch_weights.py --only yoloe sam3
    python scripts/fetch_weights.py --out-dir models

Notes:
    * `sam3.pt` is gated on Hugging Face. Request access at
      https://huggingface.co/facebook/sam3 and export an `HF_TOKEN` with
      permission to read the repo before running this script.
    * `mobileclip2_b.ts` and `yoloe-26l-seg.pt` are hosted on the Ultralytics
      GitHub releases assets CDN.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List


@dataclass(frozen=True)
class WeightSpec:
    name: str
    url: str
    approx_size_mb: int
    license_note: str
    requires_hf_token: bool = False


WEIGHTS: Dict[str, WeightSpec] = {
    "yoloe": WeightSpec(
        name="yoloe-26l-seg.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt",
        approx_size_mb=76,
        license_note="Ultralytics YOLOE (AGPL-3.0 or Ultralytics Enterprise license)",
    ),
    "mobileclip": WeightSpec(
        name="mobileclip2_b.ts",
        url="https://github.com/ultralytics/assets/releases/latest/download/mobileclip2_b.ts",
        approx_size_mb=242,
        license_note="MobileCLIP2-B TorchScript export (Apple AMLR; see apple/MobileCLIP2-B)",
    ),
    "sam3": WeightSpec(
        name="sam3.pt",
        url="https://huggingface.co/facebook/sam3/resolve/main/sam3.pt",
        approx_size_mb=3200,
        license_note="Meta SAM 3 (SAM License; gated on Hugging Face)",
        requires_hf_token=True,
    ),
}


def _download(url: str, dest: Path, headers: Dict[str, str] | None = None) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = done / total * 100.0
                print(f"\r  {dest.name}: {done / (1024 * 1024):.1f} MB / {total / (1024 * 1024):.1f} MB ({pct:.1f}%)", end="")
            else:
                print(f"\r  {dest.name}: {done / (1024 * 1024):.1f} MB", end="")
    print()
    tmp.replace(dest)


def fetch(keys: Iterable[str], out_dir: Path, force: bool = False) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[Path] = []
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    for key in keys:
        spec = WEIGHTS[key]
        dest = out_dir / spec.name
        if dest.exists() and not force:
            print(f"[skip] {dest} already exists ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            results.append(dest)
            continue
        if spec.requires_hf_token and not hf_token:
            print(
                f"[error] {spec.name} is gated on Hugging Face. Accept the license at "
                "https://huggingface.co/facebook/sam3 and set HF_TOKEN before downloading.",
                file=sys.stderr,
            )
            continue
        headers = {"Authorization": f"Bearer {hf_token}"} if (spec.requires_hf_token and hf_token) else {}
        print(f"[fetch] {spec.name} (~{spec.approx_size_mb} MB) -> {dest}")
        print(f"        license: {spec.license_note}")
        try:
            _download(spec.url, dest, headers=headers)
        except Exception as exc:  # pragma: no cover - network failure path
            print(f"[error] Failed to download {spec.name}: {exc}", file=sys.stderr)
            continue
        results.append(dest)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch AutoLabel-Pro model weights into the repo root.")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=sorted(WEIGHTS),
        default=None,
        help="Subset of weights to fetch (default: all).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Destination directory (default: repository root).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download files that already exist.")
    args = parser.parse_args()

    keys = args.only or list(WEIGHTS)
    if shutil.which("git") is None and args.out_dir == Path("."):
        print("[warn] git not found on PATH; continuing.", file=sys.stderr)
    fetch(keys, args.out_dir, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
