"""Step 2 (V6): Separate lossless .flac karaoke stems for NEW `train_gold_v2` tracks, then build &
binarize the V6 3-view K-Stage GAME dataset (`data/game_kstage_v6`).

V6 Upgrades over V5:
  1. ~5x larger clean solo-JP `train_gold_v2` dataset (zero val/test leakage!).
  2. Saves NEW karaoke stems as lossless 16-bit `.flac` (~12 MB/song vs 41 MB WAV).
  3. 3-View Domain-Bridging Augmentation on `train_gold_v2`:
       - `kar`: Mel-Band RoFormer Karaoke lead vocal (matches `deux_karaoke`)
       - `ref`: Raw reference vocal (matches `hyperace_v2` / slight backing harmony)
       - `bld`: (50% of train songs) `kar` + exact-aligned `instrumental.mp3` mixed at
                random SNR in [-24, -15] dB relative to vocal RMS! Directly trains GAME
                to stay locked onto lead vocals under residual instrumental bleed!
  4. Preserves exact pretrained GAME-1.0 `lang_map = {"en": 1, "ja": 2, "yue": 3, "zh": 4}`.
  5. Deletes temporary `train_raw/waveforms` and `valid_raw/waveforms` immediately after
     GPU mel binarization completes to reclaim ~20-25 GB disk space.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
GAME_REPO = ROOT / "third_party/GAME"
if str(GAME_REPO) not in sys.path:
    sys.path.insert(0, str(GAME_REPO))

from lib.config.io import save_raw_config  # noqa: E402
from preprocessing.notes_binarizer import NotesBinarizer  # noqa: E402

from vocal_to_midi.harmony import compute_inst_shift_v2i_ms, load_aligned_instrumental  # noqa: E402
from vocal_to_midi.separate import MODEL_KARAOKE_MEL  # noqa: E402

BULK_RAW = ROOT / "data/raw/kstage_bulk"
BULK_PROC = ROOT / "data/processed_bulk"
BULK_KARAOKE = ROOT / "data/separated_bulk/karaoke"
ORIG_PROC = ROOT / "data/processed"
ORIG_DK = ROOT / "data/separated/deux_karaoke"
SPLITS_GOLD_V2 = ROOT / "configs/splits_gold_v2.json"
GAME_DATA_DIR = ROOT / "data/game_kstage_v6"

SR = 44100


def find_karaoke_stem(slug: str) -> Path | None:
    for ext in (".wav", ".flac"):
        p = BULK_KARAOKE / f"{slug}{ext}"
        if p.exists() and p.stat().st_size > 10000:
            return p
    return None


def separate_missing_karaoke_flac(slugs: list[str]) -> None:
    """Run 1-pass Mel-Band RoFormer Karaoke -> lossless .flac ONLY on slugs missing a stem."""
    BULK_KARAOKE.mkdir(parents=True, exist_ok=True)
    todo = [s for s in slugs if find_karaoke_stem(s) is None and (BULK_RAW / f"{s}.mp3").exists()]
    if not todo:
        print(f"All {len(slugs)} karaoke stems already cached!", flush=True)
        return

    from audio_separator.separator import Separator

    tmp_dir = BULK_KARAOKE / "_tmp_v6"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running 1-pass Mel-Band RoFormer Karaoke (.flac) on {len(todo)} NEW tracks...", flush=True)
    sep = Separator(
        model_file_dir=str(ROOT / "models/audio-separator"),
        output_dir=str(tmp_dir),
        output_format="FLAC",
        output_single_stem="Vocals",
        use_autocast=True,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": 4,
            "overlap": 2,
            "pitch_shift": 0,
        },
    )
    sep.load_model(model_filename=MODEL_KARAOKE_MEL)
    t0 = time.time()
    for i, slug in enumerate(todo, 1):
        src = BULK_RAW / f"{slug}.mp3"
        dst = BULK_KARAOKE / f"{slug}.flac"
        try:
            files = sep.separate(str(src))
            for f in files:
                p = tmp_dir / f if not Path(f).is_absolute() else Path(f)
                if "(Vocals)" in p.name or len(files) == 1:
                    shutil.move(str(p), str(dst))
                elif p.exists():
                    p.unlink()
        except Exception as exc:
            print(f"  WARN karaoke failed on {slug}: {exc}", flush=True)
        if i % 25 == 0 or i == len(todo):
            rate = i / max(1e-3, time.time() - t0)
            eta = (len(todo) - i) / max(1e-3, rate)
            print(f"  Karaoke .flac [{i:3d}/{len(todo)}] ({rate:.2f} tracks/s, ETA {eta/60:.1f}m)", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _midi_to_note_name(midi: int) -> str:
    return librosa.midi_to_note(int(midi), octave=True, unicode=False)


def slice_song_to_game_phrases(
    wav: np.ndarray,
    notes: list[dict[str, Any]],
    *,
    max_phrase_sec: float = 18.0,
    min_phrase_sec: float = 1.2,
    split_gap_sec: float = 0.65,
    pad_sec: float = 0.25,
) -> list[tuple[np.ndarray, list[str], list[float]]]:
    """Slice a full song + GT notes into clean 1.2-18s GAME training phrases with exact rest/note durations."""
    if not notes:
        return []
    total_sec = len(wav) / SR
    clean = [
        (float(n["audio_start_ms"]) / 1000.0, float(n["audio_end_ms"]) / 1000.0, int(n["midi"]))
        for n in sorted(notes, key=lambda x: float(x["audio_start_ms"]))
        if float(n["audio_start_ms"]) >= 0.0
        and float(n["audio_end_ms"]) / 1000.0 <= total_sec
        and (float(n["audio_end_ms"]) - float(n["audio_start_ms"])) >= 25.0
    ]
    if not clean:
        return []

    groups: list[list[tuple[float, float, int]]] = [[clean[0]]]
    for st, en, mi in clean[1:]:
        prev_en = groups[-1][-1][1]
        cur_span = en - groups[-1][0][0]
        if (st - prev_en >= split_gap_sec) or (cur_span > max_phrase_sec - 2 * pad_sec):
            groups.append([(st, en, mi)])
        else:
            groups[-1].append((st, en, mi))

    phrases: list[tuple[np.ndarray, list[str], list[float]]] = []
    for gi, g in enumerate(groups):
        p0 = max(0.0, g[0][0] - pad_sec)
        p1 = min(total_sec, g[-1][1] + pad_sec)
        if gi > 0:
            p0 = max(p0, 0.5 * (groups[gi - 1][-1][1] + g[0][0]))
        if gi + 1 < len(groups):
            p1 = min(p1, 0.5 * (g[-1][1] + groups[gi + 1][0][0]))
        dur = p1 - p0
        if dur < min_phrase_sec or dur > 22.0:
            continue

        s0 = int(round(p0 * SR))
        s1 = int(round(p1 * SR))
        seg = wav[s0:s1]
        seg_dur = len(seg) / SR

        note_names: list[str] = []
        note_durs: list[float] = []
        t_cur = 0.0
        for st, en, mi in g:
            rs = max(t_cur, st - p0)
            re = min(seg_dur, en - p0)
            if re <= rs + 0.024:
                continue
            if rs - t_cur >= 0.024:
                note_names.append("rest")
                note_durs.append(round(rs - t_cur, 5))
                t_cur = rs
            else:
                rs = t_cur
            note_names.append(_midi_to_note_name(mi))
            note_durs.append(round(re - rs, 5))
            t_cur = re
        if seg_dur - t_cur >= 0.024:
            note_names.append("rest")
            note_durs.append(round(seg_dur - t_cur, 5))
        elif note_durs:
            note_durs[-1] = round(note_durs[-1] + (seg_dur - t_cur), 5)
        if sum(1 for x in note_names if x != "rest") >= 2:
            phrases.append((seg, note_names, note_durs))
    return phrases


def _make_bleed_wav(wav_kar: np.ndarray, inst_path: Path, shift_v2i_ms: float, rng: random.Random) -> np.ndarray:
    """Mix exact-aligned instrumental.mp3 into lead vocal at random -24..-15 dB relative to active vocal RMS."""
    y_inst = load_aligned_instrumental(inst_path, sr=SR, shift_v2i_ms=shift_v2i_ms, target_len=len(wav_kar))
    v_rms = float(np.sqrt(np.mean(wav_kar[np.abs(wav_kar) > 0.01] ** 2))) if np.any(np.abs(wav_kar) > 0.01) else 0.05
    i_rms = float(np.sqrt(np.mean(y_inst[np.abs(y_inst) > 0.005] ** 2))) if np.any(np.abs(y_inst) > 0.005) else 0.05
    snr_db = rng.uniform(-24.0, -15.0)
    gain = (v_rms / max(1e-6, i_rms)) * (10.0 ** (snr_db / 20.0))
    mixed = wav_kar + gain * y_inst
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 1.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def _get_inst_shift_ms(slug: str) -> float:
    jp = BULK_RAW / f"{slug}.json"
    if not jp.exists():
        return 0.0
    try:
        d = json.loads(jp.read_text(encoding="utf-8"))
        md = d["bootstrap"]["map"]["mapJson"].get("metadata") or {}
        return compute_inst_shift_v2i_ms(md)
    except Exception:
        return 0.0


def build_raw_game_subsets(bleed_prob: float = 0.50) -> None:
    splits = json.loads(SPLITS_GOLD_V2.read_text(encoding="utf-8"))
    train_slugs = splits["train_gold_v2"]
    val_orig10 = splits["val_orig10"]
    val_gold = splits["val_gold"]

    for sub in ("train_raw", "valid_raw"):
        (GAME_DATA_DIR / sub / "waveforms").mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261130)

    def _export_train() -> int:
        out_dir = GAME_DATA_DIR / "train_raw"
        wav_dir = out_dir / "waveforms"
        rows = []
        t0 = time.time()
        n_bld = 0
        for idx, slug in enumerate(train_slugs, 1):
            gt_path = BULK_PROC / slug / "ground_truth.json"
            if not gt_path.exists():
                continue
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            notes = gt["notes_main"]

            kar_p = find_karaoke_stem(slug)
            ref_p = BULK_RAW / f"{slug}.mp3"
            inst_p = BULK_RAW / f"{slug}_inst.mp3"

            wav_kar = None
            if kar_p is not None:
                wav_kar, _ = librosa.load(str(kar_p), sr=SR, mono=True)
                for p_idx, (seg, names, durs) in enumerate(slice_song_to_game_phrases(wav_kar, notes)):
                    name = f"{slug}_kar_{p_idx:03d}"
                    wp = wav_dir / f"{name}.wav"
                    if not wp.exists():
                        sf.write(str(wp), seg.astype(np.float32), SR, subtype="PCM_16")
                    rows.append({"name": name, "language": "ja", "notes": " ".join(names), "durations": " ".join(f"{d:.5f}" for d in durs)})

            if ref_p.exists():
                wav_ref, _ = librosa.load(str(ref_p), sr=SR, mono=True)
                for p_idx, (seg, names, durs) in enumerate(slice_song_to_game_phrases(wav_ref, notes)):
                    name = f"{slug}_ref_{p_idx:03d}"
                    wp = wav_dir / f"{name}.wav"
                    if not wp.exists():
                        sf.write(str(wp), seg.astype(np.float32), SR, subtype="PCM_16")
                    rows.append({"name": name, "language": "ja", "notes": " ".join(names), "durations": " ".join(f"{d:.5f}" for d in durs)})

            # 3rd View: Instrumental-Bleed Augmentation (deterministic 50% of train songs)
            h_val = int(hashlib.md5(slug.encode()).hexdigest()[:8], 16) / float(0xFFFFFFFF)
            if wav_kar is not None and inst_p.exists() and h_val < bleed_prob:
                shift_ms = _get_inst_shift_ms(slug)
                wav_bld = _make_bleed_wav(wav_kar, inst_p, shift_ms, rng)
                n_bld += 1
                for p_idx, (seg, names, durs) in enumerate(slice_song_to_game_phrases(wav_bld, notes)):
                    name = f"{slug}_bld_{p_idx:03d}"
                    wp = wav_dir / f"{name}.wav"
                    if not wp.exists():
                        sf.write(str(wp), seg.astype(np.float32), SR, subtype="PCM_16")
                    rows.append({"name": name, "language": "ja", "notes": " ".join(names), "durations": " ".join(f"{d:.5f}" for d in durs)})

            if idx % 50 == 0 or idx == len(train_slugs):
                print(f"  Slice train [{idx:3d}/{len(train_slugs)}] phrases={len(rows)} (bleed_songs={n_bld}, {time.time()-t0:.0f}s)", flush=True)

        with (out_dir / "index.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "language", "notes", "durations"])
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)

    def _export_valid() -> int:
        out_dir = GAME_DATA_DIR / "valid_raw"
        wav_dir = out_dir / "waveforms"
        rows = []
        val_items: list[tuple[str, Path, Path, str]] = []
        for s in val_orig10:
            val_items.append((s, ORIG_PROC / s / "ground_truth.json", ORIG_DK / f"{s}.wav", "dk"))
        for s in val_gold:
            kar_p = find_karaoke_stem(s) or (BULK_RAW / f"{s}.mp3")
            val_items.append((s, BULK_PROC / s / "ground_truth.json", kar_p, "kar"))

        for slug, gt_path, audio_path, tag in val_items:
            if not audio_path.exists() or not gt_path.exists():
                continue
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            wav, _ = librosa.load(str(audio_path), sr=SR, mono=True)
            for p_idx, (seg, names, durs) in enumerate(slice_song_to_game_phrases(wav, gt["notes_main"])):
                name = f"{slug}_{tag}_{p_idx:03d}"
                wp = wav_dir / f"{name}.wav"
                if not wp.exists():
                    sf.write(str(wp), seg.astype(np.float32), SR, subtype="PCM_16")
                rows.append({"name": name, "language": "ja", "notes": " ".join(names), "durations": " ".join(f"{d:.5f}" for d in durs)})
        with (out_dir / "index.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "language", "notes", "durations"])
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)

    t0 = time.time()
    n_tr = _export_train()
    n_va = _export_valid()
    print(f"Prepared V6 GAME raw phrases in {time.time()-t0:.1f}s: train={n_tr:,} phrases, valid={n_va:,} phrases", flush=True)


class KStageNotesBinarizerV6(NotesBinarizer):
    """Subclass preserving pretrained GAME-1.0 lang_map (`ja=2`) & exact song-level train/valid split."""

    def process(self):
        self.lang_map = {"en": 1, "ja": 2, "yue": 3, "zh": 4}
        self.train_items = self.load_metadata(self.data_dir / "train_raw")
        self.valid_items = self.load_metadata(self.data_dir / "valid_raw")
        self.train_items.sort(key=lambda itm: itm.estimated_duration, reverse=True)
        self.valid_items.sort(key=lambda itm: itm.estimated_duration, reverse=True)
        print(f"Binarizing V6 K-Stage GAME dataset: train={len(self.train_items):,}, valid={len(self.valid_items):,}, lang_map={self.lang_map}", flush=True)
        with open(self.data_dir / "lang_map.json", "w", encoding="utf-8") as f:
            json.dump(self.lang_map, f, ensure_ascii=False)
        save_raw_config(self.config.features.model_dump(), self.data_dir / "feature.yaml")
        self.process_items(self.valid_items, prefix="valid", multiprocessing=False)
        self.process_items(self.train_items, prefix="train", multiprocessing=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-karaoke", action="store_true")
    parser.add_argument("--bleed-prob", type=float, default=0.50)
    parser.add_argument("--keep-waveforms", action="store_true")
    args = parser.parse_args()

    splits = json.loads(SPLITS_GOLD_V2.read_text(encoding="utf-8"))
    if not args.skip_karaoke:
        all_bulk = splits["train_gold_v2"] + splits["val_gold"] + splits["test_gold"]
        separate_missing_karaoke_flac(all_bulk)

    if not ((GAME_DATA_DIR / "train_raw/index.csv").exists() and (GAME_DATA_DIR / "valid_raw/index.csv").exists()
            and (GAME_DATA_DIR / "train_raw/index.csv").stat().st_size > 1000):
        build_raw_game_subsets(bleed_prob=args.bleed_prob)
    else:
        print("Raw V6 GAME phrases already present; proceeding directly to GPU mel binarization...", flush=True)

    os.chdir(GAME_REPO)
    from preprocessing.api import load_config_for_binarization

    cfg = load_config_for_binarization(
        GAME_REPO / "configs/midi.yaml",
        overrides=[f"binarizer.data_dir={GAME_DATA_DIR.as_posix()}", "binarizer.num_workers=0"],
    )
    binarizer = KStageNotesBinarizerV6(cfg)
    binarizer.process()
    print("V6 Binarization complete!", flush=True)

    if not args.keep_waveforms:
        for sub in ("train_raw", "valid_raw"):
            wdir = GAME_DATA_DIR / sub / "waveforms"
            if wdir.exists():
                shutil.rmtree(wdir)
                print(f"Cleaned up temporary waveforms: {wdir}", flush=True)


if __name__ == "__main__":
    main()
