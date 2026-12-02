"""Fast (~3 min) extraction of Sharp Multi-Resolution Variable-Q 36-bpo HCQT (`96ms` above MIDI 52,
`192ms` below MIDI 52) for V7.1 BeatMoraFormer, reusing the exact beat-grid slots & sync shifts
already extracted in `data/v7_tensors/`.

Strictly skips `test_orig4` and `test_gold` when `--no-test` is passed!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import librosa
import numpy as np

from vocal_to_midi.beat_mora_features import CQT_HOP, CQT_SR, N_CQT_BINS, GpuCqt36
from vocal_to_midi.harmony import align_waveform_to_vocal_timeline, compute_inst_shift_v2i_ms, load_aligned_instrumental

ROOT = Path(__file__).resolve().parents[1]
SPLITS_V2 = ROOT / "configs/splits_gold_v2.json"
V7_FM = ROOT / "data/v7_tensors/fullmix"
V7_BK = ROOT / "data/v7_tensors/bulk"
BULK_RAW = ROOT / "data/raw/kstage_bulk"
BULK_PROC = ROOT / "data/processed_bulk"
BULK_KAR = ROOT / "data/separated_bulk/karaoke"
ORIG_AUDIO = ROOT / "data/raw/audio"
ORIG_DEUX = ROOT / "data/separated/deux"
ORIG_DK = ROOT / "data/separated/deux_karaoke"


def _find_kar(slug: str) -> Path:
    for ext in (".wav", ".flac"):
        p = BULK_KAR / f"{slug}{ext}"
        if p.exists() and p.stat().st_size > 10000:
            return p
    return BULK_RAW / f"{slug}.mp3"


def _load_sync_shifts() -> dict[str, float]:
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


def _build_sharp_hcqt_for_slots(
    cqt_gpu: GpuCqt36,
    dk_16: np.ndarray,
    resid_16: np.ndarray | None,
    inst_16: np.ndarray | None,
    slot_s_sec: np.ndarray,
    slot_e_sec: np.ndarray,
    inst_tune_st: float,
    sync_shift_ms: float = 0.0,
) -> np.ndarray:
    if abs(sync_shift_ms) >= 3.0:
        dk_16 = align_waveform_to_vocal_timeline(dk_16, CQT_SR, sync_shift_ms, target_len=len(dk_16))
        if resid_16 is not None:
            resid_16 = align_waveform_to_vocal_timeline(resid_16, CQT_SR, sync_shift_ms, target_len=len(resid_16))
        if inst_16 is not None:
            inst_16 = align_waveform_to_vocal_timeline(inst_16, CQT_SR, sync_shift_ms, target_len=len(inst_16))

    dk_h1, dk_h23 = cqt_gpu.compute_hcqt(dk_16, tune_st=inst_tune_st)
    if resid_16 is not None and len(resid_16) >= CQT_SR // 2:
        res_h1, _ = cqt_gpu.compute_hcqt(resid_16, tune_st=inst_tune_st)
    else:
        res_h1 = np.zeros_like(dk_h1)
    has_inst = inst_16 is not None and len(inst_16) >= CQT_SR // 2
    if has_inst and inst_16 is not None:
        inst_h1, _ = cqt_gpu.compute_hcqt(inst_16, tune_st=inst_tune_st)
    else:
        inst_h1 = np.zeros_like(dk_h1)

    cqt_fsec = CQT_HOP / float(CQT_SR)
    T_cqt = dk_h1.shape[1]

    def _csum(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((arr.shape[0], 1), dtype=np.float64), np.cumsum(arr, axis=1, dtype=np.float64)], axis=1)

    cs_dk1, cs_dk23, cs_res, cs_inst = _csum(dk_h1), _csum(dk_h23), _csum(res_h1), _csum(inst_h1)

    def _mean_win(cs: np.ndarray, t0: float, t1: float) -> np.ndarray:
        f0 = int(np.clip(round(t0 / cqt_fsec), 0, max(0, T_cqt - 1)))
        f1 = int(np.clip(round(t1 / cqt_fsec), f0 + 1, T_cqt))
        return ((cs[:, f1] - cs[:, f0]) / max(1, f1 - f0)).astype(np.float32)

    G = len(slot_s_sec)
    hcqt = np.zeros((G, 12, N_CQT_BINS), dtype=np.float32)
    for g in range(G):
        st, en = float(slot_s_sec[g]), float(slot_e_sec[g])
        dur = max(0.02, en - st)
        mid = 0.5 * (st + en)
        wins = [
            (st - 0.15 * dur, st + 0.15 * dur),
            (st + 0.15 * dur, st + 0.45 * dur),
            (st + 0.45 * dur, st + 0.80 * dur),
            (st + 0.80 * dur, en),
        ]
        for wi, (wa, wb) in enumerate(wins):
            hcqt[g, wi] = _mean_win(cs_dk1, wa, wb)
            hcqt[g, 4 + wi] = _mean_win(cs_dk23, wa, wb)
        hcqt[g, 8] = _mean_win(cs_res, st, mid)
        hcqt[g, 9] = _mean_win(cs_res, mid, en)
        if has_inst:
            hcqt[g, 10] = _mean_win(cs_inst, st, en)
            hcqt[g, 11] = _mean_win(cs_inst, mid - 4.0, mid + 4.0)
    return hcqt.astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/v71_hcqt")
    parser.add_argument("--no-test", action="store_true")
    args = parser.parse_args()

    splits = json.loads(SPLITS_V2.read_text(encoding="utf-8"))
    fm_slugs = list(splits["val_orig10"]) + ([] if args.no_test else list(splits["test_orig4"]))
    bk_slugs = list(splits["train_gold_v2"]) + list(splits["val_gold"]) + ([] if args.no_test else list(splits["test_gold"]))
    train_set = set(splits["train_gold_v2"])
    sync_shifts = _load_sync_shifts()

    (args.out_dir / "fullmix").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "bulk").mkdir(parents=True, exist_ok=True)
    cqt_gpu = GpuCqt36(sharp_multires=True)

    t0 = time.time()
    fm_todo = [s for s in fm_slugs if (V7_FM / f"{s}.npz").exists() and not (args.out_dir / "fullmix" / f"{s}.npy").exists()]
    print(f"Extracting V7.1 sharp HCQT for {len(fm_todo)}/{len(fm_slugs)} fullmix tracks...", flush=True)
    for s in fm_todo:
        d = np.load(str(V7_FM / f"{s}.npz"))
        mix_16, _ = librosa.load(str(ORIG_AUDIO / f"{s}.mp3"), sr=CQT_SR, mono=True)
        dx_16, _ = librosa.load(str(ORIG_DEUX / f"{s}.flac"), sr=CQT_SR, mono=True)
        dk_16, _ = librosa.load(str(ORIG_DK / f"{s}.wav"), sr=CQT_SR, mono=True)
        L = min(len(mix_16), len(dx_16), len(dk_16))
        hc = _build_sharp_hcqt_for_slots(
            cqt_gpu,
            dk_16[:L].astype(np.float32),
            (dx_16[:L] - dk_16[:L]).astype(np.float32),
            (mix_16[:L] - dx_16[:L]).astype(np.float32),
            d["slot_starts_ms"] / 1000.0,
            d["slot_ends_ms"] / 1000.0,
            float(d["inst_tune_st"]),
            sync_shift_ms=0.0,
        )
        np.save(str(args.out_dir / "fullmix" / f"{s}.npy"), hc)
    print(f"  Fullmix done in {time.time()-t0:.1f}s!", flush=True)

    t1 = time.time()
    bk_todo = [s for s in bk_slugs if (V7_BK / f"{s}.npz").exists() and not (args.out_dir / "bulk" / f"{s}.npy").exists()]
    print(f"Extracting V7.1 sharp HCQT for {len(bk_todo)}/{len(bk_slugs)} bulk tracks...", flush=True)
    for i, s in enumerate(bk_todo, 1):
        d = np.load(str(V7_BK / f"{s}.npz"))
        dk_p = _find_kar(s)
        ref_p = BULK_RAW / f"{s}.mp3"
        inst_p = BULK_RAW / f"{s}_inst.mp3"
        dk_16, _ = librosa.load(str(dk_p), sr=CQT_SR, mono=True)
        ref_16, _ = librosa.load(str(ref_p), sr=CQT_SR, mono=True)
        L = min(len(dk_16), len(ref_16))
        resid_16 = (ref_16[:L] - dk_16[:L]).astype(np.float32) if dk_p != ref_p else np.zeros(L, dtype=np.float32)
        inst_16 = load_aligned_instrumental(inst_p, sr=CQT_SR, shift_v2i_ms=_get_inst_shift_ms(s), target_len=L) if inst_p.exists() else None
        sh_ms = 0.0
        if s in train_set:
            ms_raw = sync_shifts.get(s, 0.0)
            if 4.0 <= abs(ms_raw) <= 30.0:
                sh_ms = ms_raw
        hc = _build_sharp_hcqt_for_slots(
            cqt_gpu,
            dk_16[:L].astype(np.float32),
            resid_16,
            inst_16,
            d["slot_starts_ms"] / 1000.0,
            d["slot_ends_ms"] / 1000.0,
            float(d["inst_tune_st"]),
            sync_shift_ms=sh_ms,
        )
        np.save(str(args.out_dir / "bulk" / f"{s}.npy"), hc)
        if i % 100 == 0 or i == len(bk_todo):
            rate = i / max(1e-3, time.time() - t1)
            print(f"  Bulk [{i:3d}/{len(bk_todo)}] ({rate:.1f} tracks/s, ETA {(len(bk_todo)-i)/max(1e-3,rate):.0f}s)", flush=True)


if __name__ == "__main__":
    main()
