"""Step 3 (V7): Extract compact multimodal BeatMoraFormer beat-grid tensors for all 752 tracks
(`orig14` full-mix + `702 train_gold_v2` + `14 val_gold` + `22 test_gold`).

Strict isolation & zero train/inference skew:
  - Full-mix `orig14` (`val_orig10` + `test_orig4`): uses ONLY realistic production stems
    (`deux_karaoke`, `hyperace_v2`, `deux - deux_karaoke` vocal residual, `mix - deux` instrumental),
    `sync_shift_ms = 0.0`.
  - Bulk `val_gold` + `test_gold`: `sync_shift_ms = 0.0`, zero GT peeking.
  - Bulk `train_gold_v2`: applies acoustic-to-GT `med_shift_ms` sync rectification (`4 <= |shift| <= 30ms`)
    so training audio aligns tightly to the canonical beat grid.
  - Resumable: skips any `<slug>.npz` already present under `--out-fullmix` / `--out-bulk`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from vocal_to_midi.align_ja import HubertFAJapaneseAligner
from vocal_to_midi.beat_mora_features import CQT_SR, GpuCqt36, extract_beat_mora_song_tensors
from vocal_to_midi.game_soft import GameSoftExtractor
from vocal_to_midi.harmony import compute_inst_shift_v2i_ms, load_aligned_instrumental
from vocal_to_midi.quantize import QuantizeConfig, quantize_notes_to_grid

ROOT = Path(__file__).resolve().parents[1]
SPLITS_V2 = ROOT / "configs/splits_gold_v2.json"
BULK_RAW = ROOT / "data/raw/kstage_bulk"
BULK_PROC = ROOT / "data/processed_bulk"
BULK_KARAOKE = ROOT / "data/separated_bulk/karaoke"
ORIG_PROC = ROOT / "data/processed"
ORIG_AUDIO = ROOT / "data/raw/audio"
ORIG_DEUX = ROOT / "data/separated/deux"
ORIG_DK = ROOT / "data/separated/deux_karaoke"
ORIG_HA = ROOT / "data/separated/hyperace_v2"
CACHE_V6_FM = ROOT / "data/cache_v6_fullmix"
CACHE_V6_BK = ROOT / "data/cache_v6_bulk"


def _find_karaoke(slug: str) -> Path:
    for ext in (".wav", ".flac"):
        p = BULK_KARAOKE / f"{slug}{ext}"
        if p.exists() and p.stat().st_size > 10000:
            return p
    return BULK_RAW / f"{slug}.mp3"


def _load_sync_shifts() -> dict[str, float]:
    """Load audited acoustic-to-GT med_shift_ms for train_gold_v2 sync rectification."""
    shifts: dict[str, float] = {}
    for rp in (BULK_PROC / "audit_report.json", BULK_PROC / "audit_report_v2.json"):
        if not rp.exists():
            continue
        rep = json.loads(rp.read_text(encoding="utf-8"))
        for r in rep.get("records") or []:
            s = str(r.get("slug") or "")
            if "med_shift_ms" in r:
                shifts[s] = float(r["med_shift_ms"])
    return shifts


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


def _infer_is_triplet_unsupervised(cache_path: Path, bpm_changes: list[dict[str, Any]]) -> bool | None:
    if not cache_path.exists():
        return None
    try:
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        notes_raw = c.get("notes_raw") or []
        if len(notes_raw) < 20:
            return None
        _, qinfo = quantize_notes_to_grid(notes_raw, bpm_changes, QuantizeConfig(long_pe_downbeat_bonus=0.0))
        return bool(qinfo.get("is_triplet", False))
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=SPLITS_V2)
    parser.add_argument("--out-fullmix", type=Path, default=ROOT / "data/v7_tensors/fullmix")
    parser.add_argument("--out-bulk", type=Path, default=ROOT / "data/v7_tensors/bulk")
    parser.add_argument("--only-val", action="store_true", help="Extract ONLY val_orig10 + val_gold14 for quick check")
    parser.add_argument("--only-fullmix", action="store_true")
    parser.add_argument("--no-test", action="store_true", help="Skip test_orig4 & test_gold during dev")
    args = parser.parse_args()

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    if args.only_val:
        fm_slugs = list(splits["val_orig10"])
        bk_slugs = list(splits["val_gold"])
    else:
        fm_slugs = list(splits["val_orig10"]) + ([] if args.no_test else list(splits["test_orig4"]))
        bk_slugs = list(splits["train_gold_v2"]) + list(splits["val_gold"]) + ([] if args.no_test else list(splits["test_gold"]))

    train_set = set(splits["train_gold_v2"])
    sync_shifts = _load_sync_shifts()

    args.out_fullmix.mkdir(parents=True, exist_ok=True)
    args.out_bulk.mkdir(parents=True, exist_ok=True)

    gse = GameSoftExtractor()
    cqt_gpu = GpuCqt36()
    hfa_aligner = HubertFAJapaneseAligner()

    # 1. Full-mix tracks (exact production Deux stems, sync_shift=0.0!)
    fm_todo = [s for s in fm_slugs if not (args.out_fullmix / f"{s}.npz").exists()]
    print(f"Extracting V7 BeatMoraFormer tensors for {len(fm_todo)}/{len(fm_slugs)} full-mix tracks...", flush=True)
    t0 = time.time()
    for i, slug in enumerate(fm_todo, 1):
        gt = json.loads((ORIG_PROC / slug / "ground_truth.json").read_text(encoding="utf-8"))
        changes = (gt.get("tempo_map") or {}).get("bpmChanges") or [{"startMs": 0, "bpm": gt.get("bpm", 120)}]
        cp = CACHE_V6_FM / f"{slug}.json"
        c = json.loads(cp.read_text(encoding="utf-8"))
        hfa_words = c["hfa_words"]
        is_trip = _infer_is_triplet_unsupervised(cp, changes)

        dk_p = ORIG_DK / f"{slug}.wav"
        ha_p = ORIG_HA / f"{slug}.flac"
        mix_16, _ = librosa.load(str(ORIG_AUDIO / f"{slug}.mp3"), sr=CQT_SR, mono=True)
        dx_16, _ = librosa.load(str(ORIG_DEUX / f"{slug}.flac"), sr=CQT_SR, mono=True)
        dk_16, _ = librosa.load(str(dk_p), sr=CQT_SR, mono=True)
        L = min(len(mix_16), len(dx_16), len(dk_16))
        resid_16 = (dx_16[:L] - dk_16[:L]).astype(np.float32)
        inst_16 = (mix_16[:L] - dx_16[:L]).astype(np.float32)

        tensors = extract_beat_mora_song_tensors(
            gse=gse,
            cqt_gpu=cqt_gpu,
            hfa_aligner=hfa_aligner,
            dk_path=dk_p,
            ha_path=ha_p,
            resid_wav_16k=resid_16,
            inst_wav_16k=inst_16,
            bpm_changes=changes,
            hfa_words=hfa_words,
            is_triplet=is_trip,
            sync_shift_ms=0.0,
            gt_notes=gt["notes_main"],
        )
        np.savez_compressed(str(args.out_fullmix / f"{slug}.npz"), **tensors)
        print(f"  FM [{i:2d}/{len(fm_todo)}] {slug}: G={len(tensors['slot_beats'])}, M={len(tensors['mora_feats'])}, lags={len(tensors['repeat_lags'])} ({time.time()-t0:.0f}s)", flush=True)

    if args.only_fullmix:
        return

    # 2. Bulk tracks (train_gold_v2 + val_gold + optional test_gold)
    bk_todo = [s for s in bk_slugs if not (args.out_bulk / f"{s}.npz").exists() and (CACHE_V6_BK / f"{s}.json").exists()]
    print(f"Extracting V7 BeatMoraFormer tensors for {len(bk_todo)}/{len(bk_slugs)} bulk tracks...", flush=True)
    t0 = time.time()
    for i, slug in enumerate(bk_todo, 1):
        try:
            gt = json.loads((BULK_PROC / slug / "ground_truth.json").read_text(encoding="utf-8"))
            changes = (gt.get("tempo_map") or {}).get("bpmChanges") or [{"startMs": 0, "bpm": gt.get("bpm", 120)}]
            cp = CACHE_V6_BK / f"{slug}.json"
            c = json.loads(cp.read_text(encoding="utf-8"))
            hfa_words = c["hfa_words"]
            is_trip = _infer_is_triplet_unsupervised(cp, changes)

            dk_p = _find_karaoke(slug)
            ref_p = BULK_RAW / f"{slug}.mp3"
            inst_p = BULK_RAW / f"{slug}_inst.mp3"

            dk_16, _ = librosa.load(str(dk_p), sr=CQT_SR, mono=True)
            ref_16, _ = librosa.load(str(ref_p), sr=CQT_SR, mono=True)
            L = min(len(dk_16), len(ref_16))
            resid_16 = (ref_16[:L] - dk_16[:L]).astype(np.float32) if dk_p != ref_p else np.zeros(L, dtype=np.float32)
            inst_16 = (
                load_aligned_instrumental(inst_p, sr=CQT_SR, shift_v2i_ms=_get_inst_shift_ms(slug), target_len=L)
                if inst_p.exists()
                else None
            )

            # Sync-rectify ONLY train_gold_v2 tracks with 4 <= |med_shift| <= 30ms!
            sh_ms = 0.0
            if slug in train_set:
                ms_raw = sync_shifts.get(slug, 0.0)
                if 4.0 <= abs(ms_raw) <= 30.0:
                    sh_ms = ms_raw

            tensors = extract_beat_mora_song_tensors(
                gse=gse,
                cqt_gpu=cqt_gpu,
                hfa_aligner=hfa_aligner,
                dk_path=dk_p,
                ha_path=ref_p,
                resid_wav_16k=resid_16,
                inst_wav_16k=inst_16,
                bpm_changes=changes,
                hfa_words=hfa_words,
                is_triplet=is_trip,
                sync_shift_ms=sh_ms,
                gt_notes=gt["notes_main"],
            )
            if "style_vec" in tensors and slug in train_set and str(gt.get("mapper") or "").lower() == "impurepug":
                sv = tensors["style_vec"].copy()
                sv[3] = 1.0
                tensors["style_vec"] = sv
            np.savez_compressed(str(args.out_bulk / f"{slug}.npz"), **tensors)
        except Exception as exc:
            print(f"  WARN V7 extract failed on {slug}: {exc}", flush=True)

        if i % 25 == 0 or i == len(bk_todo):
            rate = i / max(1e-3, time.time() - t0)
            eta = (len(bk_todo) - i) / max(1e-3, rate)
            print(f"  V7-Bulk [{i:3d}/{len(bk_todo)}] ({rate:.2f} tracks/s, ETA {eta/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
