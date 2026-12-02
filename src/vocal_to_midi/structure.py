"""V4B: Song-Structure Repeated-Melody Consensus (Pitch & Phrase-End Offset Unification).

Discovers repeated musical sections (Verse 1 <-> Verse 2, Prechorus 1 <-> 2,
Chorus 1 <-> 2 <-> 3, including ±1..4 semitone key modulations) directly on the
beat grid, then pools GAME ensemble pitch & rhythm evidence across occurrences
to eliminate stray ±1 semitone glitches and inconsistent phrase-end offsets
without overwriting confident intentional variations.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from vocal_to_midi.quantize import _beat_to_ms, _get_seg_beat, _snap_to_subdiv

MAJOR_MASK = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float64)


def estimate_local_diatonic_scale(
    notes: list[dict[str, Any]],
    idx: int,
    window_sec: float = 25.0,
) -> tuple[set[int], float]:
    """Unsupervised local sliding-window 7-note diatonic scale estimation."""
    t_center = notes[idx]["audio_start_ms"] / 1000.0
    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        dt = abs(n["audio_start_ms"] / 1000.0 - t_center)
        if dt > window_sec:
            continue
        mf = float(n["midi_float"])
        dist = abs(mf - round(mf))
        w = (
            max(0.05, float(n["duration_ms"]) / 1000.0)
            * (1.0 - min(dist, 0.5))
            * np.exp(-0.5 * (dt / (window_sec * 0.5)) ** 2)
        )
        hist[int(round(mf)) % 12] += w
    total = hist.sum() + 1e-9
    best_k, best_score = 0, -1.0
    for k in range(12):
        score = float((hist * np.roll(MAJOR_MASK, k)).sum() / total)
        if score > best_score:
            best_score = score
            best_k = k
    mask = np.roll(MAJOR_MASK, best_k)
    return {int(i) for i in range(12) if mask[i] > 0.5}, best_score


@dataclass(frozen=True)
class StructureConfig:
    min_lag_beats: float = 16.0       # minimum distance between repeated sections (4 bars)
    lag_step_beats: float = 2.0       # candidate section lags are multiples of 2 beats (half-bar)
    beat_match_tol: float = 0.16      # beat-grid onset alignment tolerance
    min_run_pairs: int = 6            # minimum matched notes in a repeated section
    min_run_beats: float = 6.0        # minimum span (beats) of a repeated section
    max_gap_beats: float = 4.5        # max unmatched gap inside a contiguous repeated section
    max_transpose_st: int = 4         # allow up to ±4 semitone modulation (e.g. final chorus +1/+2)
    min_pitch_agree: float = 0.72     # min fraction of paired notes within ±0.85st after transpose
    borderline_frac: float = 0.18     # for 2-occurrence pairs, fix if weak note is >=0.18st from int
    confident_frac: float = 0.30      # ...and strong note is <=0.30st from int
    unify_offsets: bool = True        # unify durations across >=3 agreeing occurrences
    unify_pair_offsets: bool = True   # also unify 2-occurrence repeated-section durations (Verse 1 <-> 2)
    unify_bleed_pitches: bool = False # opt-in only: can overwrite intentional final-chorus melodic variations
    match_lyric_hooks: bool = True    # also pair short (>=4-note) repeated lyric hook lines (e.g. title refrains)
    enforce_keysig: bool = True       # break 2-occ ties in-key & snap unconfirmed borderline accidentals back into key


def _find_repeated_note_pairs(
    beats: np.ndarray,
    midi_floats: np.ndarray,
    cfg: StructureConfig,
) -> list[tuple[int, int, int]]:
    """Return list of (idx_a, idx_b, delta_semitones) for verified repeated melodic sections."""
    N = len(beats)
    if N < 2 * cfg.min_run_pairs:
        return []

    # 1. Vote for strong candidate section lags L (in multiples of lag_step_beats)
    lag_votes: dict[float, int] = defaultdict(int)
    for i in range(N):
        bi = beats[i]
        for j in range(i + 1, N):
            diff = beats[j] - bi
            if diff < cfg.min_lag_beats:
                continue
            q = round(diff / cfg.lag_step_beats) * cfg.lag_step_beats
            if abs(diff - q) <= cfg.beat_match_tol:
                lag_votes[q] += 1

    # Inspect top candidate lags that have at least min_run_pairs rhythmic hits
    cand_lags = sorted(
        [(L, cnt) for L, cnt in lag_votes.items() if cnt >= cfg.min_run_pairs],
        key=lambda x: -x[1],
    )[:40]

    verified_pairs: dict[tuple[int, int], int] = {}

    for L, _ in cand_lags:
        # Collect all rhythmically aligned (i, j) pairs at lag L (two-pointer linear scan)
        raw_pairs: list[tuple[int, int]] = []
        j = 0
        for i in range(N):
            target = beats[i] + L
            while j < N and beats[j] < target - cfg.beat_match_tol:
                j += 1
            best_j = None
            best_d = cfg.beat_match_tol
            k = j
            while k < N and beats[k] <= target + cfg.beat_match_tol:
                d = abs(beats[k] - target)
                if d <= best_d and k > i:
                    best_d = d
                    best_j = k
                k += 1
            if best_j is not None:
                raw_pairs.append((i, best_j))

        if len(raw_pairs) < cfg.min_run_pairs:
            continue

        # Split into contiguous runs (breaking whenever gap > max_gap_beats)
        runs: list[list[tuple[int, int]]] = [[raw_pairs[0]]]
        for pair in raw_pairs[1:]:
            prev_i = runs[-1][-1][0]
            if beats[pair[0]] - beats[prev_i] <= cfg.max_gap_beats:
                runs[-1].append(pair)
            else:
                runs.append([pair])

        # Verify melodic pitch-contour match (allowing constant transposition Δk) on each run
        for run in runs:
            if len(run) < cfg.min_run_pairs:
                continue
            span = beats[run[-1][0]] - beats[run[0][0]]
            if span < cfg.min_run_beats:
                continue
            # Prevent self-overlapping runs
            if run[0][1] <= run[-1][0]:
                continue
            pdiffs = np.array([midi_floats[b] - midi_floats[a] for a, b in run])
            delta_k = int(round(float(np.median(pdiffs))))
            if abs(delta_k) > cfg.max_transpose_st:
                continue
            residuals = np.abs(pdiffs - delta_k)
            agree = float(np.mean(residuals <= 0.85))
            med_res = float(np.median(residuals))
            # Check rhythmic coverage: matched pairs vs total notes in the [start, end] span
            n_in_a = run[-1][0] - run[0][0] + 1
            n_in_b = run[-1][1] - run[0][1] + 1
            cov = len(run) / max(1.0, 0.5 * (n_in_a + n_in_b))
            if agree >= cfg.min_pitch_agree and med_res <= 0.35 and cov >= 0.70:
                for a, b in run:
                    if (a, b) not in verified_pairs:
                        verified_pairs[(a, b)] = delta_k

    return [(a, b, dk) for (a, b), dk in verified_pairs.items()]


def _find_repeated_lyric_hook_pairs(
    notes: list[dict[str, Any]],
    beats: np.ndarray,
    midi_floats: np.ndarray,
    cfg: StructureConfig,
) -> list[tuple[int, int, int]]:
    """Pair short repeated lyric hook lines (e.g. 4-5 note title refrains) that have
    matching sung-kana prefixes, rhythmic intervals, and melodic contour."""
    # Group attack note indices by lyric line_idx
    lines: dict[int, list[int]] = defaultdict(list)
    for idx, n in enumerate(notes):
        li = n.get("line_idx")
        if li is not None and n.get("sung_text"):
            lines[int(li)].append(idx)
    if len(lines) < 2:
        return []

    line_keys = sorted(lines.keys())
    pairs: dict[tuple[int, int], int] = {}
    for ii in range(len(line_keys)):
        la = lines[line_keys[ii]]
        if len(la) < 4:
            continue
        ka = [str(notes[x].get("sung_text", ""))[:1] for x in la]
        for jj in range(ii + 1, len(line_keys)):
            lb = lines[line_keys[jj]]
            m = min(len(la), len(lb))
            if m < 4 or abs(len(la) - len(lb)) > 2:
                continue
            kb = [str(notes[x].get("sung_text", ""))[:1] for x in lb]
            # Compare first m attack notes' leading kana
            kana_agree = sum(1 for a_k, b_k in zip(ka[:m], kb[:m]) if a_k and a_k == b_k) / m
            if kana_agree < 0.75:
                continue
            # Check rhythmic interval consistency relative to first note of the line
            ba = beats[la[:m]] - beats[la[0]]
            bb = beats[lb[:m]] - beats[lb[0]]
            if float(np.mean(np.abs(ba - bb) <= cfg.beat_match_tol)) < 0.75:
                continue
            pdiffs = np.array([midi_floats[lb[r]] - midi_floats[la[r]] for r in range(m)])
            dk = int(round(float(np.median(pdiffs))))
            if abs(dk) > cfg.max_transpose_st:
                continue
            res = np.abs(pdiffs - dk)
            if float(np.mean(res <= 0.85)) >= 0.70 and float(np.median(res)) <= 0.35:
                for r in range(m):
                    if abs(ba[r] - bb[r]) <= cfg.beat_match_tol:
                        a, b = la[r], lb[r]
                        if (a, b) not in pairs:
                            pairs[(a, b)] = dk
    return [(a, b, dk) for (a, b), dk in pairs.items()]


def find_structure_groups(
    notes: list[dict[str, Any]],
    bpm_changes: list[dict[str, Any]],
    cfg: StructureConfig = StructureConfig(),
) -> tuple[list[list[tuple[int, int]]], np.ndarray, list[tuple[float, float, float, float]]]:
    """Discover repeated musical section equivalence classes [(note_idx, rel_transpose_st), ...].

    Returns `(groups, continuous_beats, seg_info)` without mutating `notes`.
    """
    N = len(notes)
    if N < 2 * cfg.min_run_pairs or not bpm_changes:
        return [], np.zeros(N, dtype=np.float64), []

    seg_info = [_get_seg_beat(float(n["audio_start_ms"]), bpm_changes) for n in notes]
    if len(bpm_changes) == 1:
        beats = np.array([s[0] for s in seg_info], dtype=np.float64)
    else:
        changes = sorted(bpm_changes, key=lambda x: float(x["startMs"]))
        beats_list = []
        for n in notes:
            t = float(n["audio_start_ms"])
            b_acc = 0.0
            for idx_c, c in enumerate(changes):
                s = float(c["startMs"])
                bpm = float(c["bpm"])
                eff_bpm = bpm * 2.0 if bpm < 105.0 else bpm
                bms = 60000.0 / eff_bpm
                e = float(changes[idx_c + 1]["startMs"]) if idx_c + 1 < len(changes) else float("inf")
                if t <= e:
                    b_acc += (t - s) / bms
                    break
                b_acc += (e - s) / bms
            beats_list.append(b_acc)
        beats = np.array(beats_list, dtype=np.float64)

    midi_floats = np.array([float(n.get("midi_float", n["midi"])) for n in notes], dtype=np.float64)
    pairs = _find_repeated_note_pairs(beats, midi_floats, cfg)
    if cfg.match_lyric_hooks:
        seen = {(a, b) for a, b, _ in pairs}
        for a, b, dk in _find_repeated_lyric_hook_pairs(notes, beats, midi_floats, cfg):
            if (a, b) not in seen and (b, a) not in seen:
                pairs.append((a, b, dk))
                seen.add((a, b))
    if not pairs:
        return [], beats, seg_info

    adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for a, b, dk in pairs:
        adj[a].append((b, dk))
        adj[b].append((a, -dk))

    visited = [False] * N
    groups: list[list[tuple[int, int]]] = []
    for i in range(N):
        if visited[i] or i not in adj:
            continue
        comp: list[tuple[int, int]] = []
        queue = [(i, 0)]
        visited[i] = True
        while queue:
            u, sh = queue.pop(0)
            comp.append((u, sh))
            for v, dk in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    queue.append((v, sh + dk))
        if len(comp) >= 2:
            groups.append(comp)
    return groups, beats, seg_info


def apply_structure_consensus(
    notes: list[dict[str, Any]],
    bpm_changes: list[dict[str, Any]],
    cfg: StructureConfig = StructureConfig(),
    *,
    is_triplet: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pool pitch & phrase-end offset evidence across repeated musical sections."""
    if len(notes) < 2 * cfg.min_run_pairs or not bpm_changes:
        return copy.deepcopy(notes), {"groups": 0, "pitch_fixes": 0, "offset_fixes": 0}

    out = copy.deepcopy(notes)
    N = len(out)
    groups, _, seg_info = find_structure_groups(out, bpm_changes, cfg)
    if not groups:
        return out, {"groups": 0, "pitch_fixes": 0, "offset_fixes": 0}

    midi_floats = np.array([float(n.get("midi_float", n["midi"])) for n in out], dtype=np.float64)
    midi_stds = np.array([float(n.get("midi_std", 0.15)) for n in out], dtype=np.float64)
    durs_beats = np.array([float(n["duration_ms"]) / s[2] for n, s in zip(out, seg_info)], dtype=np.float64)

    pitch_fixes = 0
    offset_fixes = 0
    keysig_fixes = 0

    # Precompute local diatonic scale membership when key-signature enforcement is active
    local_scales: list[tuple[set[int], float]] = (
        [estimate_local_diatonic_scale(out, idx, window_sec=30.0) for idx in range(N)]
        if cfg.enforce_keysig
        else []
    )
    confirmed_indices: set[int] = set()

    for comp in groups:
        # Transposed pitch floats into common base key (relative to comp[0])
        t_floats = np.array([midi_floats[idx] - sh for idx, sh in comp], dtype=np.float64)
        t_ints = np.array([int(out[idx]["midi"]) - sh for idx, sh in comp], dtype=np.int64)
        stds = np.array([midi_stds[idx] for idx, _ in comp], dtype=np.float64)

        if len(comp) >= 3:
            # Majority vote + tight cluster check (fixes stray 1-of-3 chorus glitch or bleed drop!)
            vals, counts = np.unique(t_ints, return_counts=True)
            best_pos = int(np.argmax(counts))
            maj_pitch = int(vals[best_pos])
            maj_frac = counts[best_pos] / len(comp)
            if maj_frac >= 0.60:
                for k, (idx, sh) in enumerate(comp):
                    if t_ints[k] == maj_pitch:
                        confirmed_indices.add(idx)
                    elif abs(t_ints[k] - maj_pitch) <= 2 and abs(t_floats[k] - maj_pitch) <= 1.35:
                        out[idx]["midi"] = maj_pitch + sh
                        confirmed_indices.add(idx)
                        pitch_fixes += 1
                    elif cfg.unify_bleed_pitches and abs(t_ints[k] - maj_pitch) <= 7 and (
                        maj_frac >= 0.75 or stds[k] >= 0.25 or abs(t_floats[k] - round(t_floats[k])) >= 0.22
                    ):
                        out[idx]["midi"] = maj_pitch + sh
                        confirmed_indices.add(idx)
                        pitch_fixes += 1
        elif len(comp) == 2:
            i0, sh0 = comp[0]
            i1, sh1 = comp[1]
            pdiff_abs = abs(int(t_ints[0]) - int(t_ints[1]))
            if pdiff_abs == 0:
                confirmed_indices.add(i0)
                confirmed_indices.add(i1)
            elif pdiff_abs == 1:
                d0 = abs(t_floats[0] - round(t_floats[0]))
                d1 = abs(t_floats[1] - round(t_floats[1]))
                in0 = (int(out[i0]["midi"]) % 12) in local_scales[i0][0] if cfg.enforce_keysig and local_scales[i0][1] >= 0.85 else True
                in1 = (int(out[i1]["midi"]) % 12) in local_scales[i1][0] if cfg.enforce_keysig and local_scales[i1][1] >= 0.85 else True
                if in0 and not in1 and d0 <= 0.38:
                    out[i1]["midi"] = int(t_ints[0]) + sh1
                    confirmed_indices.update((i0, i1))
                    pitch_fixes += 1
                elif in1 and not in0 and d1 <= 0.38:
                    out[i0]["midi"] = int(t_ints[1]) + sh0
                    confirmed_indices.update((i0, i1))
                    pitch_fixes += 1
                elif in0 == in1:
                    if d0 <= cfg.confident_frac and (d1 >= cfg.borderline_frac or stds[1] > stds[0] + 0.15):
                        out[i1]["midi"] = int(t_ints[0]) + sh1
                        confirmed_indices.update((i0, i1))
                        pitch_fixes += 1
                    elif d1 <= cfg.confident_frac and (d0 >= cfg.borderline_frac or stds[0] > stds[1] + 0.15):
                        out[i0]["midi"] = int(t_ints[1]) + sh0
                        confirmed_indices.update((i0, i1))
                        pitch_fixes += 1
            elif cfg.unify_bleed_pitches and 2 <= pdiff_abs <= 7:
                # Fix 2-occurrence harmony/bleed pulls when one partner is clearly uncertain or out-of-key
                d0 = abs(t_floats[0] - round(t_floats[0]))
                d1 = abs(t_floats[1] - round(t_floats[1]))
                in0 = (int(out[i0]["midi"]) % 12) in local_scales[i0][0] if cfg.enforce_keysig and local_scales[i0][1] >= 0.85 else True
                in1 = (int(out[i1]["midi"]) % 12) in local_scales[i1][0] if cfg.enforce_keysig and local_scales[i1][1] >= 0.85 else True
                bad0 = (stds[0] >= 0.28 and stds[1] <= 0.12) or (not in0 and in1 and d1 <= 0.18)
                bad1 = (stds[1] >= 0.28 and stds[0] <= 0.12) or (not in1 and in0 and d0 <= 0.18)
                if bad1 and not bad0:
                    out[i1]["midi"] = int(t_ints[0]) + sh1
                    confirmed_indices.update((i0, i1))
                    pitch_fixes += 1
                elif bad0 and not bad1:
                    out[i0]["midi"] = int(t_ints[1]) + sh0
                    confirmed_indices.update((i0, i1))
                    pitch_fixes += 1

        # Strictly grid-preserving duration unification across repeated sections (2+ occurrences!)
        sub_div = 3.0 if is_triplet else 4.0
        if cfg.unify_offsets and len(comp) >= 3:
            q_durs = [round(durs_beats[idx] * sub_div) / sub_div for idx, _ in comp]
            vals, counts = np.unique(q_durs, return_counts=True)
            bp = int(np.argmax(counts))
            if counts[bp] / len(comp) >= 0.60:
                maj_dur = float(vals[bp])
                for k, (idx, _) in enumerate(comp):
                    if 0.05 < abs(q_durs[k] - maj_dur) <= 1.5:
                        b0, s_ms, bms, _ = seg_info[idx]
                        k_end = int(round((b0 + maj_dur) * sub_div))
                        new_end = _snap_to_subdiv(_beat_to_ms(k_end / sub_div, s_ms, bms), bpm_changes, sub_div)
                        next_st = float(out[idx + 1]["audio_start_ms"]) if idx + 1 < N else float("inf")
                        if new_end >= float(out[idx]["audio_start_ms"]) + (bms / sub_div) - 1.0 and new_end <= next_st + 1.0:
                            out[idx]["audio_end_ms"] = round(new_end, 2)
                            out[idx]["duration_ms"] = round(new_end - float(out[idx]["audio_start_ms"]), 2)
                            offset_fixes += 1
        elif cfg.unify_offsets and cfg.unify_pair_offsets and len(comp) == 2:
            i0, _ = comp[0]
            i1, _ = comp[1]
            q0 = round(durs_beats[i0] * sub_div) / sub_div
            q1 = round(durs_beats[i1] * sub_div) / sub_div
            if 0.05 < abs(q0 - q1) <= 1.5:
                g0 = (float(out[i0 + 1]["audio_start_ms"]) - float(out[i0]["audio_end_ms"])) if i0 + 1 < N else 9999.0
                g1 = (float(out[i1 + 1]["audio_start_ms"]) - float(out[i1]["audio_end_ms"])) if i1 + 1 < N else 9999.0
                pe0, pe1 = g0 >= 60.0, g1 >= 60.0
                target_dur: float | None = None
                # Case A: one has a clean breath rest while the longer partner got glued shut (gap < 40ms) -> un-glue to match!
                if pe0 and (g1 < 40.0) and q0 < q1:
                    target_dur = q0
                elif pe1 and (g0 < 40.0) and q1 < q0:
                    target_dur = q1
                # Case B: both are phrase-ends (followed by rests) within 1.0 beat -> pick cleaner musical grid ending!
                elif pe0 and pe1 and abs(q0 - q1) <= 1.0:
                    def _clean_rank(idx_x: int, q_x: float) -> tuple[int, float]:
                        b0_x = seg_info[idx_x][0]
                        ke = int(round((b0_x + q_x) * sub_div))
                        # Lower rank = cleaner: whole-beat (0) < half-beat (1) < quarter-beat (2); tie-break shorter!
                        coarse = 0 if (not is_triplet and ke % 4 == 0) else (1 if (not is_triplet and ke % 2 == 0) else 2)
                        return (coarse, q_x)
                    target_dur = q0 if _clean_rank(i0, q0) <= _clean_rank(i1, q1) else q1

                if target_dur is not None:
                    for idx, q_cur in ((i0, q0), (i1, q1)):
                        if abs(q_cur - target_dur) > 0.05:
                            b0, s_ms, bms, _ = seg_info[idx]
                            k_end = int(round((b0 + target_dur) * sub_div))
                            new_end = _snap_to_subdiv(_beat_to_ms(k_end / sub_div, s_ms, bms), bpm_changes, sub_div)
                            next_st = float(out[idx + 1]["audio_start_ms"]) if idx + 1 < N else float("inf")
                            if new_end >= float(out[idx]["audio_start_ms"]) + (bms / sub_div) - 1.0 and new_end <= next_st + 1.0:
                                out[idx]["audio_end_ms"] = round(new_end, 2)
                                out[idx]["duration_ms"] = round(new_end - float(out[idx]["audio_start_ms"]), 2)
                                offset_fixes += 1

    # Post-structure diatonic key-signature cleanup: snap unconfirmed borderline accidentals back into key
    # while protecting structure-confirmed (repeated) and dead-center sustained intentional accidentals!
    if cfg.enforce_keysig:
        for idx, n in enumerate(out):
            if idx in confirmed_indices:
                continue
            pcs, fit = local_scales[idx]
            if fit < 0.85:
                continue
            mi = int(n["midi"])
            if (mi % 12) in pcs:
                continue
            mf = float(n.get("midi_float", mi))
            cands = [c for c in (mi - 1, mi + 1) if (c % 12) in pcs]
            if not cands:
                continue
            best_c = min(cands, key=lambda c: abs(mf - c))
            dist = abs(mf - best_c)
            frac = abs(mf - mi)
            dur = float(n["duration_ms"])
            if dist <= 0.85 or frac >= 0.18 or (fit >= 0.94 and not (dur >= 350.0 and frac <= 0.10)):
                n["midi"] = best_c
                keysig_fixes += 1

    return out, {
        "groups": len(groups),
        "paired_notes": sum(len(g) for g in groups),
        "pitch_fixes": pitch_fixes,
        "keysig_fixes": keysig_fixes,
        "offset_fixes": offset_fixes,
    }
