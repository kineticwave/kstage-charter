"""Lead vocal isolation using audio-separator (BS-RoFormer / Mel-Band RoFormer Karaoke)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from audio_separator.separator import Separator

ROOT = Path(__file__).resolve().parents[2]

# SOTA checkpoints supported by audio-separator
MODEL_VOCALS_BS = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
MODEL_KARAOKE_MEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"


def separate_lead_vocals(
    audio_dir: Path,
    out_dir: Path,
    slugs: list[str],
    *,
    two_pass: bool = False,
    overlap: int = 2,
    use_autocast: bool = True,
    model_dir: Path = ROOT / "models/audio-separator",
) -> None:
    """Isolate lead vocals for each track slug into out_dir/<slug>.wav.

    If two_pass=False: runs Mel-Band RoFormer Karaoke directly on the full mix
    (fast 1-pass lead vocal extraction).
    If two_pass=True: runs BS-RoFormer (vocals vs instrumental) first, then
    Mel-Band RoFormer Karaoke on the vocal stem (removes backing/harmony vocals).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pending = [s for s in slugs if not (out_dir / f"{s}.wav").exists()]
    if not pending:
        print(f"All {len(slugs)} tracks already separated in {out_dir}.")
        return

    if two_pass:
        pass1_dir = out_dir / "_pass1_vocals"
        pass1_dir.mkdir(parents=True, exist_ok=True)
        need_p1 = [s for s in pending if not (pass1_dir / f"{s}.wav").exists()]
        if need_p1:
            sep1 = Separator(
                model_file_dir=str(model_dir),
                output_dir=str(tmp_dir),
                output_format="WAV",
                output_single_stem="Vocals",
                use_autocast=use_autocast,
                mdxc_params={
                    "segment_size": 256,
                    "override_model_segment_size": False,
                    "batch_size": 4,
                    "overlap": overlap,
                    "pitch_shift": 0,
                },
            )
            sep1.load_model(model_filename=MODEL_VOCALS_BS)
            for idx, slug in enumerate(need_p1, 1):
                src = audio_dir / f"{slug}.mp3"
                t0 = time.time()
                files = sep1.separate(str(src))
                out_file = tmp_dir / files[0] if not Path(files[0]).is_absolute() else Path(files[0])
                shutil.move(str(out_file), str(pass1_dir / f"{slug}.wav"))
                print(f"[Pass 1 {idx}/{len(need_p1)}] {slug} -> vocals ({time.time() - t0:.1f}s)")

    sep2 = Separator(
        model_file_dir=str(model_dir),
        output_dir=str(tmp_dir),
        output_format="WAV",
        output_single_stem="Vocals",
        use_autocast=use_autocast,
        mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 4, "overlap": overlap, "pitch_shift": 0},
    )
    sep2.load_model(model_filename=MODEL_KARAOKE_MEL)

    for idx, slug in enumerate(pending, 1):
        src = (out_dir / "_pass1_vocals" / f"{slug}.wav") if two_pass else (audio_dir / f"{slug}.mp3")
        t0 = time.time()
        files = sep2.separate(str(src))
        out_file = tmp_dir / files[0] if not Path(files[0]).is_absolute() else Path(files[0])
        shutil.move(str(out_file), str(out_dir / f"{slug}.wav"))
        print(f"[Lead {idx}/{len(pending)}] {slug} -> lead vocals ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["dev"], help="Splits to separate (dev, test, stress)")
    parser.add_argument("--slugs", nargs="*", default=None, help="Explicit slugs override")
    parser.add_argument("--two-pass", action="store_true", help="Run BS-RoFormer vocals then Mel-RoFormer karaoke")
    args = parser.parse_args()

    splits_file = ROOT / "configs/splits.json"
    if not splits_file.exists():
        splits_file = ROOT / "data/processed/splits.json"
    splits = json.loads(splits_file.read_text(encoding="utf-8"))["splits"]
    slugs = args.slugs if args.slugs else [s for sp in args.splits for s in splits[sp]]
    tag = "roformer_2pass" if args.two_pass else "roformer_karaoke_1pass"
    separate_lead_vocals(
        ROOT / "data/raw/audio",
        ROOT / "data/separated" / tag,
        slugs,
        two_pass=args.two_pass,
    )
