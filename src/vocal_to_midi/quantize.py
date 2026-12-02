"""Smart DP rhythmic beat-grid quantizer for K-Stage karaoke charts.

Given a K-Stage `tempoMap` (bpmChanges list, or a single {startMs, bpm}):
  1. Normalizes half-time BPMs (< 105 BPM) into [105, 210] so 1/2 & 1/4 grid penalties
     always reflect physical singing speed.
  2. Automatically estimates the song's vocal-to-grid latency bias (rubato/phrasing shift)
     and detects triplet/compound feel (1/3) vs straight duple feel (1/2 / 1/4) from
     off-beat note residuals (100% unsupervised).
  3. Solves a globally optimal monotonic DP for note onsets so distinct notes never
     collapse onto the same grid slot, preferring coarser musical subdivisions (1/1 > 1/2 > 1/4 > rare 1/3).
  4. Snaps legato note offsets cleanly to the following snapped onset and phrase-end
     offsets to the best coarse rhythmic grid line.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QuantizeConfig:
    w_quarter: float = 28.0
    w_triplet: float = 42.0
    allow_duple_triplets: bool = False   # never inject stray 1/3 triplets on straight duple songs
    allow_triplet_duplets: bool = False  # never let duple 1/2 or 1/4 slots steal 1/3 grid notes on compound-meter songs
    off_coarse_bonus: float = 15.0
    long_pe_downbeat_bonus: float = 35.0 # strongly prefer whole-beat / half-bar / downbeat ends on sustained notes
    long_pe_min_beats: float = 1.5
    gap_close_frac: float = 0.45
    min_note_gap_ms: float = 25.0
    force_triplet: bool | None = None    # None = auto-detect; True/False = override
    min_grid_coherence: float = 0.25     # skip quantization if circular onset concentration max(R2,R3,R4) < thr (wrong/untimed BPM)


def _get_seg_beat(t_ms: float, bpm_changes: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    """Return (beat_in_segment, seg_start_ms, eff_beat_ms, eff_bpm)."""
    changes = sorted(bpm_changes, key=lambda x: float(x["startMs"]))
    active = changes[0]
    for c in changes:
        if t_ms >= float(c["startMs"]) - 1e-6:
            active = c
        else:
            break
    bpm = float(active["bpm"])
    eff_bpm = bpm * 2.0 if bpm < 105.0 else bpm
    beat_ms = 60000.0 / eff_bpm
    start_ms = float(active["startMs"])
    return (t_ms - start_ms) / beat_ms, start_ms, beat_ms, eff_bpm


def _beat_to_ms(beat: float, start_ms: float, beat_ms: float) -> float:
    return start_ms + beat * beat_ms


def _snap_to_subdiv(t_ms: float, bpm_changes: list[dict[str, Any]], sub_div: float, mode: str = "nearest") -> float:
    """Snap a timestamp strictly to a `1 / sub_div` beat grid slot (zero off-grid fallback)."""
    b, s_ms, bms, _ = _get_seg_beat(t_ms, bpm_changes)
    if mode == "ceil":
        k = int(np.ceil(b * sub_div - 1e-6))
    elif mode == "floor":
        k = int(np.floor(b * sub_div + 1e-6))
    else:
        k = int(round(b * sub_div))
    return _beat_to_ms(k / sub_div, s_ms, bms)


def quantize_notes_to_grid(
    notes: list[dict[str, Any]],
    bpm_changes: list[dict[str, Any]],
    cfg: QuantizeConfig = QuantizeConfig(),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Snap note onsets and offsets to the song's rhythmic beat grid via monotonic DP."""
    if not notes or not bpm_changes:
        return copy.deepcopy(notes), {}

    sorted_notes = sorted(notes, key=lambda n: float(n["audio_start_ms"]))
    raw_b = [_get_seg_beat(float(n["audio_start_ms"]), bpm_changes) for n in sorted_notes]

    # 0. Grid-coherence guard: detect completely untimed / mismatched tempo maps via circular concentration
    if len(raw_b) >= 20 and cfg.min_grid_coherence > 0.0:
        bs_arr = np.array([b for b, _, _, _ in raw_b], dtype=np.float64)
        grid_R = max(
            float(np.abs(np.mean(np.exp(1j * 2.0 * np.pi * k * bs_arr))))
            for k in (2.0, 3.0, 4.0)
        )
        if grid_R < cfg.min_grid_coherence:
            return copy.deepcopy(sorted_notes), {
                "is_triplet": False,
                "is_half_dominant": False,
                "phase_bias_ms": 0.0,
                "grid_coherence": round(grid_R, 3),
                "grid_skipped": True,
            }
    else:
        grid_R = 1.0

    # 1. Estimate initial vocal-to-grid latency bias on integer beats (grid-agnostic)
    int_res = [(b - round(b)) * bms for b, _, bms, _ in raw_b if abs(b - round(b)) * bms < 55.0]
    init_bias = float(np.clip(np.median(int_res), -25.0, 25.0)) if len(int_res) >= 10 else 0.0

    # 2. Detect 1/3 triplet feel vs straight 1/2 / 1/4 feel from off-beat notes
    corr_b = [_get_seg_beat(float(n["audio_start_ms"]) - init_bias, bpm_changes) for n in sorted_notes]
    ob3, ob4, e2_all = [], [], []
    for b, _, bms, _ in corr_b:
        e1 = abs(b - round(b))
        e2_all.append(abs((b - round(b * 2) / 2.0) * bms))
        if e1 > 0.16:
            ob4.append(abs((b - round(b * 4) / 4.0) * bms))
            ob3.append(abs((b - round(b * 3) / 3.0) * bms))

    med_ob3 = float(np.median(ob3)) if len(ob3) >= 10 else 999.0
    med_ob4 = float(np.median(ob4)) if len(ob4) >= 10 else 999.0
    if cfg.force_triplet is not None:
        is_triplet = cfg.force_triplet
    else:
        is_triplet = (med_ob3 < med_ob4 * 0.88) and (med_ob3 < 35.0)
    is_half_dominant = (not is_triplet) and (float(np.percentile(e2_all, 80)) < 38.0)

    # 3. Refine vocal latency bias relative to detected primary grid
    ref_div = 3 if is_triplet else (2 if is_half_dominant else 4)
    res = np.array([(b - round(b * ref_div) / ref_div) * bms for b, _, bms, _ in raw_b])
    inliers = res[np.abs(res) < 45.0]
    phase_bias_ms = float(np.clip(np.median(inliers), -25.0, 25.0)) if len(inliers) >= 10 else init_bias

    def get_candidates(t_ms: float, is_offset: bool = False, is_long_pe: bool = False) -> list[tuple[float, float]]:
        t_corr = t_ms - phase_bias_ms
        b, s_ms, bms, _ = _get_seg_beat(t_corr, bpm_changes)
        cands: list[tuple[float, float]] = []
        # Whole beats (with extra downbeat / half-bar preference on sustained phrase-end offsets!)
        for k in (int(np.floor(b)), int(np.ceil(b))):
            t_g = _beat_to_ms(float(k), s_ms, bms)
            pen = -3.0
            if is_long_pe and cfg.long_pe_downbeat_bonus > 0:
                pen -= cfg.long_pe_downbeat_bonus
                if k % 4 == 0:
                    pen -= 0.45 * cfg.long_pe_downbeat_bonus
                elif k % 2 == 0:
                    pen -= 0.25 * cfg.long_pe_downbeat_bonus
            cands.append((t_g, abs(t_g - t_corr) + pen))
        if is_triplet:
            p3 = 0.0 + (6.0 if is_offset else 0.0)
            for k in (int(np.floor(b * 3)), int(np.ceil(b * 3))):
                t_g = _beat_to_ms(k / 3.0, s_ms, bms)
                cands.append((t_g, abs(t_g - t_corr) + p3))
            if cfg.allow_triplet_duplets:
                for k in (int(np.floor(b * 2)), int(np.ceil(b * 2))):
                    t_g = _beat_to_ms(k / 2.0, s_ms, bms)
                    pen = 24.0 + (0.35 * cfg.long_pe_downbeat_bonus if is_long_pe else 0.0)
                    cands.append((t_g, abs(t_g - t_corr) + pen))
                if not is_offset:
                    for k in (int(np.floor(b * 4)), int(np.ceil(b * 4))):
                        t_g = _beat_to_ms(k / 4.0, s_ms, bms)
                        cands.append((t_g, abs(t_g - t_corr) + cfg.w_triplet))
        else:
            # Half beats (straight duple feel)
            for k in (int(np.floor(b * 2)), int(np.ceil(b * 2))):
                t_g = _beat_to_ms(k / 2.0, s_ms, bms)
                pen = 0.0 + (0.35 * cfg.long_pe_downbeat_bonus if is_long_pe else 0.0)
                cands.append((t_g, abs(t_g - t_corr) + pen))
            p4 = (cfg.w_quarter + 18.0) if is_half_dominant else (cfg.w_quarter + (cfg.off_coarse_bonus if is_offset else 0.0))
            if is_long_pe:
                p4 += 2.0 * max(15.0, cfg.long_pe_downbeat_bonus)
            if bms / 4.0 >= 38.0:
                for k in (int(np.floor(b * 4)), int(np.ceil(b * 4))):
                    t_g = _beat_to_ms(k / 4.0, s_ms, bms)
                    cands.append((t_g, abs(t_g - t_corr) + p4))
            # Never emit stray 1/3 triplet offsets (or onsets unless explicitly enabled) on duple songs
            if cfg.allow_duple_triplets and not is_offset:
                for k in (int(np.floor(b * 3)), int(np.ceil(b * 3))):
                    t_g = _beat_to_ms(k / 3.0, s_ms, bms)
                    cands.append((t_g, abs(t_g - t_corr) + cfg.w_triplet))
        cands.sort(key=lambda x: x[1])
        uniq: list[tuple[float, float]] = []
        for t_g, cost in cands:
            if all(abs(t_g - u[0]) > 2.0 for u in uniq):
                uniq.append((t_g, cost))
        return uniq[:6]

    # 4. Monotonic DP for note onsets
    N = len(sorted_notes)
    cand_lists = [get_candidates(float(n["audio_start_ms"]), is_offset=False) for n in sorted_notes]
    dp = [np.full(len(c), 1e18) for c in cand_lists]
    back = [np.full(len(c), -1, dtype=int) for c in cand_lists]
    for j, (_, cost) in enumerate(cand_lists[0]):
        dp[0][j] = cost
    for i in range(1, N):
        prev_c, cur_c = cand_lists[i - 1], cand_lists[i]
        for j, (t_cur, cost_cur) in enumerate(cur_c):
            best_v, best_p = 1e18, -1
            for p, (t_prev, _) in enumerate(prev_c):
                if t_cur > t_prev + cfg.min_note_gap_ms:
                    v = dp[i - 1][p] + cost_cur
                    if v < best_v:
                        best_v, best_p = v, p
            if best_p == -1:
                best_p = int(np.argmin(dp[i - 1]))
                best_v = dp[i - 1][best_p] + cost_cur + 200.0
            dp[i][j] = best_v
            back[i][j] = best_p

    chosen = [0] * N
    chosen[-1] = int(np.argmin(dp[-1]))
    for i in range(N - 2, -1, -1):
        chosen[i] = int(back[i + 1][chosen[i + 1]])

    sub_div = 3.0 if is_triplet else 4.0
    out = copy.deepcopy(sorted_notes)
    for i in range(N):
        t_snap = cand_lists[i][chosen[i]][0]
        if i > 0 and t_snap <= out[i - 1]["audio_start_ms"] + 2.0:
            # Strict grid invariant: advance to the exact next grid slot rather than emitting raw ms!
            b_prev, s_ms, bms_prev, _ = _get_seg_beat(out[i - 1]["audio_start_ms"], bpm_changes)
            k_next = int(round(b_prev * sub_div)) + 1
            t_snap = _beat_to_ms(k_next / sub_div, s_ms, bms_prev)
        out[i]["audio_start_ms"] = round(t_snap, 2)

    # 5. Snap offsets cleanly (strictly on grid — zero raw-ms fallbacks!)
    for i in range(N):
        b_st, s_ms, bms, _ = _get_seg_beat(out[i]["audio_start_ms"], bpm_changes)
        step = bms / (3.0 if is_triplet else (2.0 if is_half_dominant else 4.0))
        orig_gap = (float(sorted_notes[i + 1]["audio_start_ms"]) - float(sorted_notes[i]["audio_end_ms"])) if i + 1 < N else 9999.0
        next_st = out[i + 1]["audio_start_ms"] if i + 1 < N else float("inf")
        min_grid_end = _beat_to_ms((int(round(b_st * sub_div)) + 1) / sub_div, s_ms, bms)

        if i + 1 < N and orig_gap <= max(65.0, cfg.gap_close_frac * step):
            out[i]["audio_end_ms"] = round(max(min_grid_end, next_st), 2) if next_st >= min_grid_end - 1.0 else round(next_st, 2)
        else:
            raw_dur_beats = (float(sorted_notes[i]["audio_end_ms"]) - out[i]["audio_start_ms"]) / bms
            is_long_pe = raw_dur_beats >= cfg.long_pe_min_beats
            off_cands = get_candidates(float(sorted_notes[i]["audio_end_ms"]), is_offset=True, is_long_pe=is_long_pe)
            valid = [
                (t_g, c)
                for t_g, c in off_cands
                if t_g >= min_grid_end - 1.0 and t_g <= next_st + 1.0
            ]
            if valid:
                out[i]["audio_end_ms"] = round(min(valid, key=lambda x: x[1])[0], 2)
            else:
                t_fb = _snap_to_subdiv(float(sorted_notes[i]["audio_end_ms"]), bpm_changes, sub_div, mode="nearest")
                t_fb = max(min_grid_end, t_fb)
                if i + 1 < N and t_fb > next_st + 1.0:
                    t_fb = _snap_to_subdiv(next_st, bpm_changes, sub_div, mode="floor")
                    if t_fb < out[i]["audio_start_ms"] + 1.0:
                        t_fb = next_st
                out[i]["audio_end_ms"] = round(t_fb, 2)
        out[i]["duration_ms"] = round(out[i]["audio_end_ms"] - out[i]["audio_start_ms"], 2)

    info = {
        "is_triplet": is_triplet,
        "is_half_dominant": is_half_dominant,
        "phase_bias_ms": round(phase_bias_ms, 1),
        "med_offbeat_err3_ms": round(med_ob3, 1),
        "med_offbeat_err4_ms": round(med_ob4, 1),
        "grid_coherence": round(grid_R, 3),
        "grid_skipped": False,
    }
    return out, info
