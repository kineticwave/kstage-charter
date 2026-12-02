"""Bootstrap third_party repos (GAME, HubertFA), HubertFA ONNX, and V7.1 BeatMoraFormer checkpoints.

Usage:
  uv run python scripts/setup_models.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
MODELS = ROOT / "models"

DEFAULT_RELEASE_BASE = "https://github.com/kineticwave/kstage-charter/releases/download/v7.1.0"

REPOS = {
    "GAME": "https://github.com/openvpi/GAME.git",
    "HubertFA": "https://github.com/wolfgitpr/HubertFA.git",
}

ZIP_ASSETS = [
    (
        "HubertFA ONNX",
        "https://github.com/wolfgitpr/HubertFA/releases/download/v0.0.7/1218_hfa_model_new_dict.zip",
        MODELS / "HubertFA",
        None,
    ),
]


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}", flush=True)

    def _reporthook(blocks: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        done = min(blocks * block_size, total_size)
        pct = 100.0 * done / total_size
        mb_done = done / (1024 * 1024)
        mb_tot = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  {mb_done:6.1f} / {mb_tot:6.1f} MB ({pct:5.1f}%)")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=_reporthook)
        if tmp.exists():
            sys.stdout.write("\n")
            sys.stdout.flush()
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _download_and_extract_zip(url: str, dest_dir: Path, sentinel: Path | None = None) -> None:
    check = sentinel or dest_dir
    if check.exists() and (check.is_file() or any(check.iterdir())):
        print(f"[skip] {dest_dir} already exists", flush=True)
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir.parent / f".{dest_dir.name}.download.zip"
    try:
        _download_file(url, zip_path)
        print(f"[extract] {zip_path.name} -> {dest_dir}", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
    finally:
        zip_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap GAME, HubertFA, and V7.1 BeatMoraFormer weights.")
    parser.add_argument(
        "--release-base",
        type=str,
        default=DEFAULT_RELEASE_BASE,
        help=f"Base URL for model release assets (default: {DEFAULT_RELEASE_BASE})",
    )
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Only clone third_party repos and download HubertFA ONNX (skip custom V7.1 weights).",
    )
    args = parser.parse_args()
    base = args.release_base.rstrip("/")

    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    for name, url in REPOS.items():
        dest = THIRD_PARTY / name
        if dest.exists():
            print(f"[skip] {dest} already exists", flush=True)
        else:
            print(f"[clone] {url} -> {dest}", flush=True)
            subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)

    for _label, url, dest_dir, sentinel in ZIP_ASSETS:
        _download_and_extract_zip(url, dest_dir, sentinel=sentinel)

    if not args.skip_weights:
        for fname in ("beat_mora_former_v71.pt", "beat_mora_former_v7.pt"):
            dest = MODELS / fname
            if dest.exists():
                print(f"[skip] {dest} already exists", flush=True)
            else:
                _download_file(f"{base}/{fname}", dest)

        for sz in ("small", "med", "large"):
            exp_dir = THIRD_PARTY / "GAME" / "experiments" / f"game_kstage_v6_{sz}"
            _download_and_extract_zip(
                f"{base}/game_kstage_v6_{sz}.zip",
                exp_dir,
                sentinel=exp_dir / "model_best_ema.pt",
            )

    print("\nAll third-party repos and V7.1 checkpoints are ready!", flush=True)


if __name__ == "__main__":
    main()
