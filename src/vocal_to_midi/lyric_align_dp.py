"""V4A: Global Monotonic DP Lyric-to-Note Aligner (100% Lyric-Preserving).

Aligns EVERY input lyric mora (from HubertFA forced alignment) onto detected
notes so that ZERO lyrics are ever dropped:
  - Diphthong/coda tails (あいうえおんー) merge cleanly as a 2nd atom on the
    preceding note when GAME did not split them (matching native K-Stage charting).
  - Consonant-onset CV moras strongly prefer their own note — automatically
    rescuing drifted HubertFA timestamps onto nearby unassigned GAME notes!
  - Genuine pitch-change melismas become native K-Stage `hold` notes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

DIPHTHONG_TAIL_KANAS = set("あいうえおぁぃぅぇぉアイウエオァィゥェォんンー〜～")


def is_diphthong_tail_mora(w: dict[str, Any], prev_w: dict[str, Any] | None) -> bool:
    """True if mora w is a pure vowel / moraic N / prolonged mark immediately following another mora."""
    if prev_w is None:
        return False
    gap = float(w["start"]) - float(prev_w["end"])
    if gap > 0.12:
        return False
    k = (w.get("kana") or "").strip()
    return bool(k) and all(ch in DIPHTHONG_TAIL_KANAS for ch in k)


@dataclass(frozen=True)
class LyricDPConfig:
    band_notes: int = 45             # DP search half-width around nearest note
    max_time_cost_ms: float = 900.0  # cap time deviation so drifted HFA yields to structure
    diph_merge_cost_ms: float = 45.0 # cheap to attach vowel/coda tail (い/う/ん/ー) onto prev note
    crushed_merge_cost_ms: float = 180.0
    cv_merge_cost_ms: float = 480.0  # expensive to crush a CV mora onto another note
    extra_merge_cost_ms: float = 320.0
    hold_diff_pitch_ms: float = 110.0  # cost to leave a pitch-changing legato note as `hold`
    hold_same_pitch_ms: float = 340.0  # cost to leave a same-pitch or post-silence note blank
    phrase_gap_ms: float = 120.0


def _mora_time_dist_ms(note_start_ms: float, w: dict[str, Any]) -> float:
    vs_ms = float(w["vowel_start"]) * 1000.0
    st_ms = float(w["start"]) * 1000.0
    d_vs = abs(note_start_ms - vs_ms)
    # If HubertFA smeared a long consonant (>150ms), allow matching anywhere in [start, vowel_start]
    if vs_ms - st_ms > 150.0:
        if st_ms <= note_start_ms <= vs_ms:
            return 0.0
        return min(d_vs, abs(note_start_ms - st_ms))
    return d_vs


def align_lyrics_to_notes_dp(
    notes: list[dict[str, Any]],
    hfa_words: list[dict[str, Any]],
    cfg: LyricDPConfig = LyricDPConfig(),
) -> list[dict[str, Any]]:
    """Globally optimal monotonic assignment of ALL hfa_words onto notes (100% lyric recall)."""
    out = copy.deepcopy(notes)
    if not out or not hfa_words:
        return out

    N = len(out)
    M = len(hfa_words)
    note_starts = np.array([float(n["audio_start_ms"]) for n in out], dtype=np.float64)
    note_ends = np.array([float(n["audio_end_ms"]) for n in out], dtype=np.float64)
    note_midis = np.array([int(n["midi"]) for n in out], dtype=np.int64)

    # Precompute skip-note (hold) cost for each note j (cost of leaving note j lyricless)
    hold_cost = np.zeros(N, dtype=np.float64)
    for j in range(N):
        if j == 0:
            # First note of song is almost never a hold!
            hold_cost[j] = cfg.hold_same_pitch_ms * 1.5
        else:
            gap = note_starts[j] - note_ends[j - 1]
            if gap < cfg.phrase_gap_ms and note_midis[j] != note_midis[j - 1]:
                hold_cost[j] = cfg.hold_diff_pitch_ms
            else:
                hold_cost[j] = cfg.hold_same_pitch_ms
    hold_prefix = np.concatenate([[0.0], np.cumsum(hold_cost)])

    # Precompute merge cost & time-reliability weight for each mora i
    # Crushed CV moras (<35ms) have UNRELIABLE HubertFA timestamps (often drifted to a reverb tail),
    # so downweight their time cost instead of letting them crush onto a single note!
    merge_cost = np.zeros(M, dtype=np.float64)
    time_weight = np.ones(M, dtype=np.float64)
    for i in range(M):
        w = hfa_words[i]
        dur_ms = (float(w["end"]) - float(w["start"])) * 1000.0
        if dur_ms < 35.0:
            time_weight[i] = 0.15
        if i > 0:
            prev_w = hfa_words[i - 1]
            if is_diphthong_tail_mora(w, prev_w):
                merge_cost[i] = cfg.diph_merge_cost_ms
            else:
                merge_cost[i] = cfg.cv_merge_cost_ms

    # Band bounds [lo[i], hi[i]] for each mora i around its nearest note
    lo = np.zeros(M, dtype=np.int64)
    hi = np.zeros(M, dtype=np.int64)
    for i, w in enumerate(hfa_words):
        vs_ms = float(w["vowel_start"]) * 1000.0
        center = int(np.searchsorted(note_starts, vs_ms))
        center = max(0, min(N - 1, center))
        lo[i] = max(0, center - cfg.band_notes)
        hi[i] = min(N - 1, center + cfg.band_notes)
    # Enforce monotonic band compatibility so a valid path ALWAYS exists
    for i in range(1, M):
        lo[i] = max(lo[i], lo[i - 1])
        hi[i] = max(hi[i], lo[i])
    for i in range(M - 2, -1, -1):
        hi[i] = min(hi[i], hi[i + 1])
        lo[i] = min(lo[i], hi[i])

    INF = 1e18
    dp: list[np.ndarray] = []
    back: list[np.ndarray] = []
    # Also track how many moras are already stacked on the current note (for soft >2 penalty)
    stack_cnt: list[np.ndarray] = []

    # Base case i = 0
    w0 = hfa_words[0]
    L0 = hi[0] - lo[0] + 1
    dp0 = np.full(L0, INF, dtype=np.float64)
    bk0 = np.full(L0, -1, dtype=np.int64)
    sc0 = np.ones(L0, dtype=np.int64)
    for off_j in range(L0):
        j = lo[0] + off_j
        tc = time_weight[0] * min(_mora_time_dist_ms(note_starts[j], w0), cfg.max_time_cost_ms)
        dp0[off_j] = tc + hold_prefix[j]  # cost of skipping notes 0..j-1
    dp.append(dp0)
    back.append(bk0)
    stack_cnt.append(sc0)

    # DP recurrence i = 1 .. M-1
    for i in range(1, M):
        wi = hfa_words[i]
        l_prev, h_prev = int(lo[i - 1]), int(hi[i - 1])
        l_cur, h_cur = int(lo[i]), int(hi[i])
        L_cur = h_cur - l_cur + 1
        dp_cur = np.full(L_cur, INF, dtype=np.float64)
        bk_cur = np.full(L_cur, -1, dtype=np.int64)
        sc_cur = np.ones(L_cur, dtype=np.int64)

        dp_prev = dp[i - 1]
        sc_prev = stack_cnt[i - 1]

        # Track best strictly-earlier state: best_val = min_{k < j} (dp_prev[k] - hold_prefix[k+1])
        # Then cost of jumping from k to j (k < j) is best_val + hold_prefix[j]!
        best_val = INF
        best_k = -1
        k_ptr = l_prev

        for off_j in range(L_cur):
            j = l_cur + off_j
            while k_ptr < j and k_ptr <= h_prev:
                val = dp_prev[k_ptr - l_prev] - hold_prefix[k_ptr + 1]
                if val < best_val:
                    best_val = val
                    best_k = k_ptr
                k_ptr += 1

            tc = time_weight[i] * min(_mora_time_dist_ms(note_starts[j], wi), cfg.max_time_cost_ms)

            # Option 1: jump from best k < j (start fresh note j)
            c_jump = best_val + hold_prefix[j] + tc if best_k >= 0 else INF

            # Option 2: merge onto same note j (from k == j)
            c_merge = INF
            if l_prev <= j <= h_prev:
                prev_cnt = int(sc_prev[j - l_prev])
                extra_p = cfg.extra_merge_cost_ms * max(0, prev_cnt - 1)
                c_merge = dp_prev[j - l_prev] + merge_cost[i] + extra_p + 0.35 * tc

            if c_jump <= c_merge:
                dp_cur[off_j] = c_jump
                bk_cur[off_j] = best_k
                sc_cur[off_j] = 1
            else:
                dp_cur[off_j] = c_merge
                bk_cur[off_j] = j
                sc_cur[off_j] = int(sc_prev[j - l_prev]) + 1

        dp.append(dp_cur)
        back.append(bk_cur)
        stack_cnt.append(sc_cur)

    # Backtrack from best ending state (including trailing skipped notes after j_end)
    last_l = int(lo[M - 1])
    last_dp = dp[M - 1]
    best_total = INF
    best_j = last_l
    for off_j in range(len(last_dp)):
        j = last_l + off_j
        tot = last_dp[off_j] + (hold_prefix[N] - hold_prefix[j + 1])
        if tot < best_total:
            best_total = tot
            best_j = j

    assigned: list[list[dict[str, Any]]] = [[] for _ in range(N)]
    cur_j = best_j
    for i in range(M - 1, -1, -1):
        assigned[cur_j].append(hfa_words[i])
        if i > 0:
            cur_j = int(back[i][cur_j - int(lo[i])])

    for j in range(N):
        wlist = list(reversed(assigned[j]))
        if wlist:
            w0 = wlist[0]
            out[j]["sung_text"] = "".join((w.get("kana") or w.get("word") or "") for w in wlist)
            out[j]["romaji"] = " ".join(w.get("word", "") for w in wlist).strip()
            out[j]["lyric_kind"] = "attack"
            out[j]["display_surface"] = w0.get("surface", "")
            out[j]["tok_idx"] = w0.get("tok_idx")
            out[j]["span_idx"] = w0.get("span_idx", w0.get("tok_idx"))
            out[j]["line_idx"] = w0.get("line_idx")
            out[j]["subline_idx"] = w0.get("subline_idx")
            out[j]["atoms_meta"] = [
                {
                    "kana": w.get("kana") or w.get("word") or "",
                    "surface": w.get("surface", ""),
                    "tok_idx": w.get("tok_idx"),
                    "span_idx": w.get("span_idx", w.get("tok_idx")),
                    "line_idx": w.get("line_idx"),
                    "subline_idx": w.get("subline_idx"),
                    "prefix_sokuon": w.get("prefix_sokuon"),
                }
                for w in wlist
            ]
        else:
            out[j]["sung_text"] = ""
            out[j]["lyric_kind"] = "hold"
            out[j].pop("atoms_meta", None)
    return out


def merge_same_pitch_holds(notes: list[dict[str, Any]], max_gap_ms: float = 150.0) -> list[dict[str, Any]]:
    """Merge any `hold` (melisma) note that shares the exact same MIDI pitch as its preceding note.

    Eliminates both `attack(P) -> hold(P)` and `hold(P) -> hold(P)` redundancies cleanly.
    """
    if not notes:
        return []
    out: list[dict[str, Any]] = [copy.deepcopy(notes[0])]
    for n in notes[1:]:
        prev = out[-1]
        is_hold = (n.get("lyric_kind") == "hold") or (not str(n.get("sung_text") or "").strip())
        gap = float(n["audio_start_ms"]) - float(prev["audio_end_ms"])
        if is_hold and int(n["midi"]) == int(prev["midi"]) and gap <= max_gap_ms:
            new_end = max(float(prev["audio_end_ms"]), float(n["audio_end_ms"]))
            prev["audio_end_ms"] = round(new_end, 2)
            prev["duration_ms"] = round(new_end - float(prev["audio_start_ms"]), 2)
        else:
            out.append(copy.deepcopy(n))
    return out
