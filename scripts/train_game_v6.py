"""Step 3 (V6): Fine-tune GAME-1.0-{small, medium, large} on `data/game_kstage_v6`, export EMA
checkpoints to ONNX (opset 17, NO --dynamo), and clean up intermediate Lightning `.ckpt` files.

Uses exact pretrained `model_with_ema.pt` initialization (`training.finetuning.pretraining_enabled=true`),
`bf16-mixed`, `ema_decay=0.996`, and scaled steps for the ~7.2x larger V6 3-view dataset (86h50m).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME_REPO = ROOT / "third_party/GAME"
GAME_DATA = ROOT / "data/game_kstage_v6"
PY = sys.executable

SCALE_SPECS = {
    "small": {
        "exp_name": "game_kstage_v6_small",
        "out_onnx": ROOT / "models/GAME-kstage-v6-small-onnx",
        "pretrain": ROOT / "models/GAME-1.0-pt/small/GAME-1.0-small/model_with_ema.pt",
        "overrides": [
            "model.embedding_dim=128",
            "model.encoder.kwargs.dim=128",
            "model.encoder.kwargs.num_heads=4",
            "model.segmenter.kwargs.dim=128",
            "model.segmenter.kwargs.num_heads=4",
            "model.estimator.kwargs.dim=128",
            "model.estimator.kwargs.num_heads=4",
            "training.dataloader.max_batch_frames=16000",
            "training.dataloader.max_batch_size=16",
            "training.dataloader.max_val_batch_frames=12000",
            "training.dataloader.max_val_batch_size=12",
            "training.optimizer.kwargs.lr=6.0e-5",
            "training.lr_scheduler.kwargs.step_size=1500",
            "training.lr_scheduler.kwargs.gamma=0.7",
            "training.trainer.max_steps=4500",
            "training.trainer.val_every_n_units=300",
            "training.trainer.accumulate_grad_batches=2",
        ],
    },
    "medium": {
        "exp_name": "game_kstage_v6_med",
        "out_onnx": ROOT / "models/GAME-kstage-v6-med-onnx",
        "pretrain": ROOT / "models/GAME-1.0-pt/medium/GAME-1.0-medium/model_with_ema.pt",
        "overrides": [
            "training.dataloader.max_batch_frames=12000",
            "training.dataloader.max_batch_size=12",
            "training.dataloader.max_val_batch_frames=8000",
            "training.dataloader.max_val_batch_size=8",
            "training.optimizer.kwargs.lr=5.0e-5",
            "training.lr_scheduler.kwargs.step_size=1500",
            "training.lr_scheduler.kwargs.gamma=0.7",
            "training.trainer.max_steps=4500",
            "training.trainer.val_every_n_units=300",
            "training.trainer.accumulate_grad_batches=2",
        ],
    },
    "large": {
        "exp_name": "game_kstage_v6_large",
        "out_onnx": ROOT / "models/GAME-kstage-v6-large-onnx",
        "pretrain": ROOT / "models/GAME-1.0-pt/large/GAME-1.0-large/model_with_ema.pt",
        "overrides": [
            "model.encoder.kwargs.num_layers=8",
            "model.segmenter.kwargs.num_layers=16",
            "model.segmenter.kwargs.latent_layer_idx=12",
            "model.estimator.kwargs.num_layers=8",
            "training.dataloader.max_batch_frames=7000",
            "training.dataloader.max_batch_size=8",
            "training.dataloader.max_val_batch_frames=6000",
            "training.dataloader.max_val_batch_size=6",
            "training.optimizer.kwargs.lr=3.5e-5",
            "training.lr_scheduler.kwargs.step_size=1200",
            "training.lr_scheduler.kwargs.gamma=0.7",
            "training.trainer.max_steps=3600",
            "training.trainer.val_every_n_units=300",
            "training.trainer.accumulate_grad_batches=3",
        ],
    },
}


def pick_best_ckpt(exp_dir: Path) -> Path:
    """Pick lowest-loss checkpoint (`total_loss=...` or `val_loss=...`), else highest step."""
    ckpts = [p for p in exp_dir.glob("*.ckpt") if p.name != "last.ckpt"]
    if not ckpts:
        last = exp_dir / "last.ckpt"
        if last.exists():
            return last
        raise FileNotFoundError(f"No checkpoints found in {exp_dir}")

    scored = []
    for p in ckpts:
        m = re.search(r"(?:total_loss|val_loss)=([0-9]+(?:\.[0-9]+)?)", p.name)
        if m:
            scored.append((float(m.group(1)), p))
    if scored:
        scored.sort(key=lambda x: x[0])
        return scored[0][1]

    def _step(p: Path) -> int:
        m = re.search(r"steps?_?=?(\d+)", p.name)
        return int(m.group(1)) if m else int(p.stat().st_mtime)

    ckpts.sort(key=_step)
    return ckpts[-1]


def train_and_export(scale: str, *, force: bool = False, export_only: bool = False) -> None:
    spec = SCALE_SPECS[scale]
    out_onnx: Path = spec["out_onnx"]
    if (out_onnx / "encoder.onnx").exists() and not force:
        print(f"[{scale}] ONNX already exported at {out_onnx}; skipping.", flush=True)
        return

    exp_dir = GAME_REPO / "experiments" / spec["exp_name"]
    t0 = time.time()
    if not export_only:
        common_overrides = [
            f"binarizer.data_dir={GAME_DATA.as_posix()}",
            "training.augmentation.natural_noise.enabled=false",
            "training.augmentation.rir_reverb.enabled=false",
            "training.dataloader.num_workers=6",
            "training.optimizer.kwargs.weight_decay=0.01",
            "training.trainer.devices=1",
            "training.trainer.precision=bf16-mixed",
            "training.trainer.log_every_n_steps=50",
            "training.finetuning.pretraining_enabled=true",
            f"training.finetuning.pretraining_from={spec['pretrain'].as_posix()}",
            "training.weight_averaging.ema_enabled=true",
            "training.weight_averaging.ema_decay=0.996",
        ]
        cmd = [
            PY,
            "train.py",
            "--config",
            "configs/midi.yaml",
            "--exp-name",
            spec["exp_name"],
            "--restart",
        ]
        for ov in common_overrides + spec["overrides"]:
            cmd.extend(["--override", ov])

        print(f"\n=== [{scale.upper()}] Fine-tuning GAME-1.0-{scale} on V6 dataset -> {exp_dir} ===", flush=True)
        subprocess.run(cmd, cwd=str(GAME_REPO), check=True)
        print(f"[{scale}] Training finished in {(time.time()-t0)/60:.1f}m!", flush=True)

    best_ckpt = pick_best_ckpt(exp_dir)
    print(f"[{scale}] Selected best checkpoint: {best_ckpt.name}", flush=True)

    ema_pt = exp_dir / "model_best_ema.pt"
    if ema_pt.exists():
        ema_pt.unlink()
    subprocess.run([PY, "reduce.py", str(best_ckpt), str(ema_pt)], cwd=str(GAME_REPO), check=True)

    if out_onnx.exists():
        shutil.rmtree(out_onnx)
    subprocess.run(
        [PY, "deploy.py", "-m", str(ema_pt), "-o", str(out_onnx), "--opset-version", "17"],
        cwd=str(GAME_REPO),
        check=True,
    )
    print(f"[{scale}] Exported EMA ONNX (opset 17) -> {out_onnx}", flush=True)

    # Immediately delete large intermediate Lightning .ckpt files to save disk space!
    freed = 0
    for ck in exp_dir.glob("*.ckpt"):
        freed += ck.stat().st_size
        ck.unlink()
    print(f"[{scale}] Reclaimed {freed / (1024**3):.2f} GB of intermediate .ckpt files.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scales", nargs="+", choices=["small", "medium", "large", "all"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    scales = ["small", "medium", "large"] if "all" in args.scales else args.scales
    for sc in scales:
        train_and_export(sc, force=args.force, export_only=args.export_only)


if __name__ == "__main__":
    main()
