"""Automatic BPM and beat-offset (downbeat phase) detection using CPJKU `beat_this`
+ robust circular phase coherence fitting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def fit_tempo_map_from_beats(
    beats: np.ndarray,
    downbeats: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit an exact constant-BPM (or dominant-BPM) K-Stage `bpmChanges` entry from neural beat times.

    Uses steady-core beat filtering (ignoring rubato intros/outros) + fine circular phase
    coherence maximization over BPM candidates to avoid 20ms frame quantization error.
    """
    beats = np.asarray(beats, dtype=np.float64)
    downbeats = np.asarray(downbeats, dtype=np.float64)
    if len(beats) < 4:
        return [{"startMs": 0, "bpm": 120.0}], {"bpm": 120.0, "start_ms": 0, "coherence": 0.0, "p80_ms": 999.0}

    # 1. Identify steady-tempo core beats (filters out ritardando/rubato intros & outros!)
    ibis = np.diff(beats)
    med_ibi = float(np.median(ibis))
    inlier_ibi = np.abs(ibis - med_ibi) < 0.08 * med_ibi
    # Keep beats participating in steady intervals
    steady_mask = np.zeros(len(beats), dtype=bool)
    steady_mask[:-1] |= inlier_ibi
    steady_mask[1:] |= inlier_ibi
    core_beats = beats[steady_mask] if steady_mask.sum() >= 8 else beats

    good_ibis = ibis[inlier_ibi] if inlier_ibi.sum() >= 4 else ibis
    coarse_bpm = 60.0 / float(np.mean(good_ibis))

    # 2. Fine circular coherence search ±4 BPM around coarse_bpm (including exact int & .5 BPMs)
    lo = max(50.0, coarse_bpm - 4.0)
    hi = coarse_bpm + 4.0
    cands = np.linspace(lo, hi, 401)
    half_ints = np.arange(max(50.0, np.floor(lo)), np.ceil(hi) + 0.5, 0.5)
    cands = np.unique(np.concatenate([cands, half_ints]))

    best_score = -1.0
    best_bpm = coarse_bpm
    best_phase = 0.0
    for bpm in cands:
        bsec = 60.0 / bpm
        ang = 2.0 * np.pi * (core_beats / bsec)
        c, s = float(np.mean(np.cos(ang))), float(np.mean(np.sin(ang)))
        r = float(np.hypot(c, s))
        # Tiny tie-breaker for exact integer / half-integer DAW BPMs
        bonus = 0.005 if abs(bpm - round(bpm)) < 1e-6 else (0.0015 if abs(bpm * 2 - round(bpm * 2)) < 1e-6 else 0.0)
        if r + bonus > best_score:
            best_score = r + bonus
            best_bpm = float(bpm)
            best_phase = (float(np.arctan2(s, c)) % (2.0 * np.pi)) / (2.0 * np.pi) * bsec

    # Refine phase using ONLY beats within 40ms of the winning grid (Huber/inlier phase lock!)
    bsec = 60.0 / best_bpm
    res = (core_beats - best_phase) - np.round((core_beats - best_phase) / bsec) * bsec
    tight = core_beats[np.abs(res) < 0.040]
    if len(tight) >= 8:
        ang = 2.0 * np.pi * (tight / bsec)
        best_phase = (float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))) % (2.0 * np.pi)) / (2.0 * np.pi) * bsec

    # Normalize ultra-slow double-grouped detections (< 75 BPM -> 2x, e.g. 68 -> 136 BPM)
    out_bpm = best_bpm * 2.0 if best_bpm < 75.0 else best_bpm
    out_bsec = 60.0 / out_bpm
    # Re-lock phase modulo out_bsec
    best_phase = best_phase % out_bsec

    # Align startMs to the earliest inlier downbeat on the fitted grid
    if len(downbeats) > 0:
        # Pick earliest downbeat that falls close to the steady grid
        db_res = np.abs((downbeats - best_phase) - np.round((downbeats - best_phase) / out_bsec) * out_bsec)
        good_dbs = downbeats[db_res < 0.050]
        db0 = float(good_dbs[0]) if len(good_dbs) > 0 else float(downbeats[0])
        k0 = round((db0 - best_phase) / out_bsec)
        start_ms = round((best_phase + k0 * out_bsec) * 1000.0)
        bar_ms = 4.0 * out_bsec * 1000.0
        while start_ms - bar_ms >= 0:
            start_ms = round(start_ms - bar_ms)
    else:
        start_ms = round(best_phase * 1000.0)

    all_res_ms = np.abs((beats - best_phase) - np.round((beats - best_phase) / out_bsec) * out_bsec) * 1000.0
    p80_ms = float(np.percentile(all_res_ms, 80))

    bpm_clean = int(round(out_bpm)) if abs(out_bpm - round(out_bpm)) < 1e-6 else round(out_bpm, 2)
    bpm_changes = [{"startMs": int(max(0, start_ms)), "bpm": bpm_clean}]
    info = {
        "bpm": bpm_clean,
        "start_ms": int(max(0, start_ms)),
        "coherence": round(float(best_score), 4),
        "p80_drift_ms": round(p80_ms, 1),
        "n_beats": int(len(beats)),
    }
    return bpm_changes, info


def detect_tempo_map(
    audio_path: Path,
    *,
    device: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run `beat_this` on full-mix audio and return (bpmChanges, diagnostic_info)."""
    import torch
    from beat_this.inference import File2Beats

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    f2b = File2Beats(checkpoint_path="final0", device=dev, dbn=False)
    beats, downbeats = f2b(str(audio_path))
    return fit_tempo_map_from_beats(beats, downbeats)
