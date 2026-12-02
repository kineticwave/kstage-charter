"""V7 BeatMoraFormer Multimodal Beat-Grid Feature Extractor.

Builds compact, 100% pitch-equivariant beat-grid slot tensors for an entire song:
  1. `hcqt` [G, 12, 180] float16: GPU 36-bpo (33c/bin, MIDI 36..95.67) 3-stem Harmonic CQT:
       - ch 0..3 : Lead vocal (`dk`) fundamental h=1 across 4 temporal sub-slices [-15..15%, 15..45%, 45..80%, 80..100%]
       - ch 4..7 : Lead vocal (`dk`) harmonics h=2+3 across 4 temporal sub-slices
       - ch 8..9 : Vocal harmony residual (`dx - dk` / `ref - kar`) early & late h=1
       - ch 10..11: Aligned instrumental (`mix - dx` / `_inst.mp3`, tuning-locked) slot-body & +-4s local-key h=1
  2. `game_pitch` [G, 3, 60] float16: Un-truncated V6 GAME-{small, medium, large} 257-bin pitch probs
     evaluated directly on beat-grid slots [g, g+1), folded onto exact integer MIDI 36..95 (aligned 1:3 with hcqt!).
  3. `slot_feats` [G, 38] float32:
       - [0..11] : 6 {dk, ha} x {S, M, L} continuous soft_bd max near slot_start & inside slot_body
       - [12..17]: GAME voicing_mass_{s,m,l}, pitch_entropy, rms_db_mean, rms_slope
       - [18..21]: 4-sub-slice vocal RMS dB relative to song p95
       - [22..29]: HubertFA phonetic posteriors (ph_edge_onset, ph_edge_body, vowel, cons, sp, sp_tail, hfa_onset_dens, hfa_end_dens)
       - [30..37]: Beat-grid musical phase (sin/cos beat%4, sin/cos beat%1, is_downbeat, bpm_norm, is_triplet, has_inst)
  4. `mora_feats` [M, 14] float32: Per-mora linguistic & HubertFA timing features for monotonic cross-attention.
  5. `repeat_lags` [K, 4] int32: Exact bar-lag structural repeats `(bar_a, bar_b, st_shift, sim_x1000)`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from vocal_to_midi.align_ja import JA_NUCLEUS_PHONEMES, HubertFAJapaneseAligner
from vocal_to_midi.game_soft import GameSoftExtractor, decode_fused_pitch_probs, fold_257_to_semitone_probs
from vocal_to_midi.harmony import INST_SR, align_waveform_to_vocal_timeline
from vocal_to_midi.lyric_align_dp import is_diphthong_tail_mora
from vocal_to_midi.quantize import _beat_to_ms, _get_seg_beat

DEVOICED_CV_KANA: set[str] = {
    "き", "し", "ち", "つ", "く", "す", "ひ", "ふ", "ぴ", "ぷ",
    "キ", "シ", "チ", "ツ", "ク", "ス", "ヒ", "フ", "ピ", "プ",
}


def _normalize_changes(bpm_changes: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Sort bpm_changes and normalize half-time BPM (<105 -> 2x) matching quantize._get_seg_beat."""
    if not bpm_changes:
        return [{"startMs": 0.0, "bpm": 120.0}]
    out = []
    for c in sorted(bpm_changes, key=lambda x: float(x["startMs"])):
        bpm = float(c["bpm"])
        eff_bpm = bpm * 2.0 if bpm < 105.0 else bpm
        out.append({"startMs": float(c["startMs"]), "bpm": eff_bpm})
    return out

MIDI_MIN = 36   # C2 (65.41 Hz)
N_PITCH = 60    # MIDI 36..95 (C2..B6)
BINS_PER_SEMI = 3
N_CQT_BINS = N_PITCH * BINS_PER_SEMI  # 180 bins (36 bpo)
CQT_SR = 16000
CQT_HOP = 160   # exact 100 fps (10ms)
CQT_NFFT = 8192 # 1.95 Hz frequency resolution


class GpuCqt36:
    """Fast PyTorch GPU 36-bpo Constant-Q filterbank (exact 100 fps, ~0.04s per song on RTX 4080)."""

    def __init__(self, device: str = "cuda", sharp_multires: bool = False) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sr = CQT_SR
        self.hop = CQT_HOP
        self.n_fft = CQT_NFFT
        self.sharp_multires = sharp_multires
        self.freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.sr)  # [4097]
        self.window = torch.hann_window(self.n_fft, device=self.device)
        self.win_short = torch.hann_window(1536, device=self.device)  # 96ms for MIDI >= 52 (5.3x sharper!)
        self.win_med = torch.hann_window(3072, device=self.device)    # 192ms for MIDI 36..51
        # Cache filterbank for tuning=0.0; rebuild cheaply if |tune_st| > 0.03
        self._fb_cache: dict[int, torch.Tensor] = {}

    def _get_filterbank(self, tune_st: float = 0.0) -> torch.Tensor:
        """Build [237, 4097] frequency-domain Gaussian/triangular CQT matrix covering MIDI 36..114.67 (h=1,2,3)."""
        key = int(round(tune_st * 20.0))  # 0.05-st cache granularity
        if key in self._fb_cache:
            return self._fb_cache[key]
        t_sh = key / 20.0
        # Need 180 + 57 = 237 bins so h=3 (+19.02st = +57 bins) fits for all 180 fundamental bins!
        n_ext = N_CQT_BINS + 57
        midi_grid = MIDI_MIN + (np.arange(n_ext, dtype=np.float64) / BINS_PER_SEMI) + t_sh
        f_centers = 440.0 * (2.0 ** ((midi_grid - 69.0) / 12.0))
        q = 1.0 / (2.0 ** (1.0 / (12.0 * BINS_PER_SEMI)) - 1.0)  # ~51.4
        bw = np.maximum(f_centers / q, 2.2 * (self.sr / self.n_fft))  # floor at 2.2 FFT bins

        fb = np.zeros((n_ext, len(self.freqs)), dtype=np.float32)
        for k, (fc, b) in enumerate(zip(f_centers, bw)):
            # Gaussian response in linear frequency with sigma = 0.45 * bw
            sigma = max(1.8, 0.45 * b)
            lo = max(1, int(np.floor((fc - 3.5 * sigma) / (self.sr / self.n_fft))))
            hi = min(len(self.freqs), int(np.ceil((fc + 3.5 * sigma) / (self.sr / self.n_fft))) + 1)
            if hi > lo:
                w = np.exp(-0.5 * ((self.freqs[lo:hi] - fc) / sigma) ** 2)
                w /= (w.sum() + 1e-8)
                fb[k, lo:hi] = w.astype(np.float32)

        t_fb = torch.from_numpy(fb).to(self.device)
        if len(self._fb_cache) > 32:
            self._fb_cache.clear()
        self._fb_cache[key] = t_fb
        return t_fb

    @torch.inference_mode()
    def compute_hcqt(self, wav_16k: np.ndarray, *, tune_st: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Compute (h1 [180, T], h23 [180, T]) log-magnitude CQT at 100 fps."""
        if len(wav_16k) < self.hop * 2:
            return np.zeros((N_CQT_BINS, 1), dtype=np.float32), np.zeros((N_CQT_BINS, 1), dtype=np.float32)
        x = torch.from_numpy(np.asarray(wav_16k, dtype=np.float32)).to(self.device)
        fb = self._get_filterbank(tune_st)  # [237, 4097]
        if self.sharp_multires:
            # Variable-Q Multi-Resolution STFT (zero-padded to n_fft=8192 for exact 1.95Hz bin spacing):
            #   - 192ms window (3072) for low bins k < 48 (MIDI 36..51, 65..165 Hz)
            #   -  96ms window (1536) for mid/high vocal bins k >= 48 (MIDI 52+, 5.3x sharper on 16th notes!)
            spec_med = torch.stft(
                x, n_fft=self.n_fft, hop_length=self.hop, win_length=3072,
                window=self.win_med, center=True, return_complex=True,
            ).abs() * (float(self.n_fft) / 3072.0)
            spec_short = torch.stft(
                x, n_fft=self.n_fft, hop_length=self.hop, win_length=1536,
                window=self.win_short, center=True, return_complex=True,
            ).abs() * (float(self.n_fft) / 1536.0)
            cqt_lo = torch.matmul(fb[:48], spec_med)
            cqt_hi = torch.matmul(fb[48:], spec_short)
            cqt_ext = torch.cat([cqt_lo, cqt_hi], dim=0)
        else:
            spec = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop,
                win_length=self.n_fft,
                window=self.window,
                center=True,
                return_complex=True,
            ).abs()  # [4097, T]
            cqt_ext = torch.matmul(fb, spec)  # [237, T]
        cqt_log = torch.log1p(cqt_ext * 20.0)
        # Per-song robust normalization (95th percentile)
        scale = torch.quantile(cqt_log.reshape(-1)[::8], 0.95).clamp(min=0.25)
        cqt_norm = (cqt_log / scale).clamp(0.0, 2.5)
        h1 = cqt_norm[:N_CQT_BINS]
        h2 = cqt_norm[36 : 36 + N_CQT_BINS]
        h3 = cqt_norm[57 : 57 + N_CQT_BINS]
        h23 = 0.60 * h2 + 0.40 * h3
        return h1.cpu().numpy().astype(np.float32), h23.cpu().numpy().astype(np.float32)


def build_beat_grid_slots(
    bpm_changes: list[dict[str, Any]],
    audio_dur_sec: float,
    *,
    is_triplet: bool = False,
) -> dict[str, np.ndarray]:
    """Generate canonical discrete beat-grid slots covering [0, audio_dur_sec]."""
    norm = _normalize_changes(bpm_changes)
    sub_div = 3 if is_triplet else 4
    dur_ms = audio_dur_sec * 1000.0

    starts_ms: list[float] = []
    ends_ms: list[float] = []
    beats: list[float] = []
    sub_idx: list[int] = []
    bpms: list[float] = []

    cum_beat = 0.0
    for si, ch in enumerate(norm):
        s_ms = float(ch["startMs"])
        bpm = float(ch["bpm"])
        bms = 60000.0 / bpm
        next_s_ms = float(norm[si + 1]["startMs"]) if si + 1 < len(norm) else dur_ms
        seg_end_ms = min(dur_ms, next_s_ms)

        # Cover from 0 if first segment starts > 0
        k_start = int(math.floor((0.0 - s_ms) / (bms / sub_div))) if si == 0 and s_ms > 0 else 0
        k_end = int(math.ceil((seg_end_ms - s_ms) / (bms / sub_div)))
        for k in range(k_start, k_end):
            t0 = s_ms + (k / sub_div) * bms
            t1 = s_ms + ((k + 1) / sub_div) * bms
            if t1 <= 0.0 or t0 >= dur_ms:
                continue
            if si + 1 < len(norm) and t0 >= next_s_ms - 1.0:
                break
            t0_c = max(0.0, t0)
            t1_c = min(dur_ms, next_s_ms if si + 1 < len(norm) else dur_ms, t1)
            if t1_c - t0_c < 15.0:
                continue
            starts_ms.append(t0_c)
            ends_ms.append(t1_c)
            beats.append(cum_beat + (k / sub_div))
            sub_idx.append(k % sub_div)
            bpms.append(bpm)
        if si + 1 < len(norm):
            cum_beat += max(0.0, (next_s_ms - s_ms) / bms)

    return {
        "slot_starts_ms": np.array(starts_ms, dtype=np.float64),
        "slot_ends_ms": np.array(ends_ms, dtype=np.float64),
        "slot_beats": np.array(beats, dtype=np.float32),
        "slot_sub_idx": np.array(sub_idx, dtype=np.int16),
        "slot_bpms": np.array(bpms, dtype=np.float32),
        "sub_div": np.array(sub_div, dtype=np.int16),
    }


def detect_is_triplet_from_soft_bd(
    soft_bd_sum: np.ndarray,
    bpm_changes: list[dict[str, Any]],
    timestep: float = 0.01,
) -> bool:
    """Unsupervised triplet-vs-duple feel detector directly from continuous soft-boundary peaks."""
    from scipy.ndimage import maximum_filter1d
    loc_max = maximum_filter1d(soft_bd_sum, size=7, mode="constant", cval=0.0)
    pks = np.flatnonzero((soft_bd_sum >= 1.2) & (soft_bd_sum >= loc_max - 1e-6))
    if len(pks) < 30:
        return False
    norm = _normalize_changes(bpm_changes)
    ob3, ob4 = [], []
    for f in pks:
        t_ms = float(f) * timestep * 1000.0
        b, _, bms, _ = _get_seg_beat(t_ms, norm)
        e2 = abs(b * 2.0 - round(b * 2.0)) * (bms / 2.0)
        if e2 > 22.0:
            ob3.append(abs(b * 3.0 - round(b * 3.0)) * (bms / 3.0))
            ob4.append(abs(b * 4.0 - round(b * 4.0)) * (bms / 4.0))
    if len(ob3) < 12:
        return False
    med3, med4 = float(np.median(ob3)), float(np.median(ob4))
    return (med3 < med4 * 0.88) and (med3 < 35.0)


def compute_beat_lag_structure(
    game_pitch_mean: np.ndarray,
    slot_beats: np.ndarray,
    hfa_words: list[dict[str, Any]],
    slot_starts_ms: np.ndarray,
    *,
    bar_beats: float = 4.0,
    min_sim: float = 0.72,
    max_pairs: int = 256,
) -> np.ndarray:
    """Find exact repeated-section bar pairs `(bar_a, bar_b, st_shift, sim_x1000)` directly on the beat grid!

    Immune to merged-note cardinality mismatch because matching happens on fixed beat-slot chroma + lyric trigrams!
    """
    G = len(slot_beats)
    if G < 64:
        return np.zeros((0, 4), dtype=np.int32)
    b0 = float(slot_beats[0])
    bar_ids = np.floor((slot_beats - b0 + 1e-4) / bar_beats).astype(np.int32)
    n_bars = int(bar_ids.max()) + 1
    if n_bars < 8:
        return np.zeros((0, 4), dtype=np.int32)

    # Build 2-bar (8-beat) pitch-class contour vectors (8 half-beat steps x 12 pitch classes = 96-D)
    # Using GAME pitch distribution folded to 12 pitch classes!
    pc_slot = np.zeros((G, 12), dtype=np.float32)
    for k in range(N_PITCH):
        pc_slot[:, (MIDI_MIN + k) % 12] += game_pitch_mean[:, k]
    act = pc_slot.sum(axis=-1, keepdims=True)
    pc_norm = pc_slot / (act + 1e-5)

    # Pool each bar into 8 half-beat bins -> [n_bars, 8, 12]
    bar_vec = np.zeros((n_bars, 8, 12), dtype=np.float32)
    bar_act = np.zeros(n_bars, dtype=np.float32)
    for g in range(G):
        bi = int(bar_ids[g])
        if 0 <= bi < n_bars:
            phase = int(np.clip(math.floor(((slot_beats[g] - b0) % bar_beats) * 2.0), 0, 7))
            bar_vec[bi, phase] += pc_norm[g]
            bar_act[bi] += float(act[g, 0])

    # Also build per-bar lyric kana strings for strong lyric-hook verification
    bar_kana: list[str] = [""] * n_bars
    if hfa_words and len(slot_starts_ms) > 0:
        for w in hfa_words:
            vs_ms = float(w["vowel_start"]) * 1000.0
            gi = int(np.clip(np.searchsorted(slot_starts_ms, vs_ms, side="right") - 1, 0, G - 1))
            bi = int(bar_ids[gi])
            if 0 <= bi < n_bars:
                bar_kana[bi] += str(w.get("kana") or "")[:1]

    # Compare 2-bar windows (a, b) separated by >= 4 bars across key shifts in {-3..+3}
    pairs: list[tuple[int, int, int, int]] = []
    # Pre-normalize 2-bar vectors for shift=0..11
    win_len = 2
    n_win = n_bars - win_len + 1
    if n_win < 6:
        return np.zeros((0, 4), dtype=np.int32)

    w_vecs = np.stack([bar_vec[i : i + win_len] for i in range(n_win)], axis=0)  # [W, 2, 8, 12]
    w_flat = w_vecs.reshape(n_win, -1)
    w_norms = np.linalg.norm(w_flat, axis=1)
    w_act = np.array([bar_act[i : i + win_len].sum() for i in range(n_win)])
    active_w = (w_norms > 0.5) & (w_act > 1.5)

    for sh in (0, 1, -1, 2, -2, 3, -3):
        shifted = np.roll(w_vecs, shift=sh, axis=-1).reshape(n_win, -1)
        sim_mat = (w_flat @ shifted.T) / (np.outer(w_norms, w_norms) + 1e-6)
        for a in range(n_win):
            if not active_w[a]:
                continue
            ka = bar_kana[a] + bar_kana[a + 1]
            for b in range(a + 4, n_win):
                if not active_w[b]:
                    continue
                s_val = float(sim_mat[a, b])
                if s_val < (min_sim if sh == 0 else min_sim + 0.08):
                    continue
                # Boost if lyrics also share bigrams
                kb = bar_kana[b] + bar_kana[b + 1]
                if len(ka) >= 4 and len(kb) >= 4:
                    bg_a = {ka[i : i + 2] for i in range(len(ka) - 1)}
                    bg_b = {kb[i : i + 2] for i in range(len(kb) - 1)}
                    jacc = len(bg_a & bg_b) / max(1, len(bg_a | bg_b))
                    s_val = min(1.0, s_val + 0.15 * jacc)
                pairs.append((a, b, sh, int(round(s_val * 1000))))

    if not pairs:
        return np.zeros((0, 4), dtype=np.int32)
    # Keep best shift per (a, b) pair, then top `max_pairs`
    best_by_ab: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for p in pairs:
        k = (p[0], p[1])
        if k not in best_by_ab or p[3] > best_by_ab[k][3]:
            best_by_ab[k] = p
    top = sorted(best_by_ab.values(), key=lambda x: x[3], reverse=True)[:max_pairs]
    return np.array(top, dtype=np.int32)


def _extract_hfa_phonetic_curves(
    aligner: HubertFAJapaneseAligner | None,
    wav_dk_path: Path,
    audio_dur_sec: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (ph_classes [4, T_hfa] = [sp, vowel, nasal, cons], ph_edge [T_hfa], frame_sec)."""
    if aligner is None:
        return np.zeros((4, 1), dtype=np.float32), np.zeros((1,), dtype=np.float32), 0.02
    wav_h, _ = librosa.load(str(wav_dk_path), sr=aligner.sr, mono=True)
    fl, el = aligner._infer_logits_chunked(wav_h)  # [1, V, T], [1, T]
    logits = fl[0]  # [V, T]
    # Softmax across vocab V
    l_max = logits.max(axis=0, keepdims=True)
    ex = np.exp(logits - l_max)
    probs = ex / (ex.sum(axis=0, keepdims=True) + 1e-8)  # [V, T]
    edge = 1.0 / (1.0 + np.exp(-np.clip(el[0], -20.0, 20.0)))  # [T]

    vocab = aligner.vocab["vocab"]
    sp_ids = [vocab[k] for k in ("SP", "AP") if k in vocab]
    nasal_ids = [vocab[k] for k in ("ja/N", "N") if k in vocab]
    vowel_ids = [vocab[k] for k in JA_NUCLEUS_PHONEMES if k in vocab and k not in ("ja/N", "N")]
    used = set(sp_ids) | set(nasal_ids) | set(vowel_ids)
    cons_ids = [idx for idx in range(probs.shape[0]) if idx not in used]

    T = probs.shape[1]
    out = np.zeros((4, T), dtype=np.float32)
    if sp_ids:
        out[0] = probs[sp_ids].sum(axis=0)
    if vowel_ids:
        out[1] = probs[vowel_ids].sum(axis=0)
    if nasal_ids:
        out[2] = probs[nasal_ids].sum(axis=0)
    if cons_ids:
        out[3] = probs[cons_ids].sum(axis=0)
    return out, edge.astype(np.float32), float(aligner.frame_sec)


def _pool_cqt_subslice(cqt: np.ndarray, t0: float, t1: float, frame_sec: float) -> np.ndarray:
    T = cqt.shape[1]
    f0 = int(np.clip(round(t0 / frame_sec), 0, max(0, T - 1)))
    f1 = int(np.clip(round(t1 / frame_sec), f0 + 1, T))
    return cqt[:, f0:f1].mean(axis=1)


def extract_beat_mora_song_tensors(
    *,
    gse: GameSoftExtractor,
    cqt_gpu: GpuCqt36,
    hfa_aligner: HubertFAJapaneseAligner | None,
    dk_path: Path,
    ha_path: Path | None,
    resid_wav_16k: np.ndarray | None,
    inst_wav_16k: np.ndarray | None,
    bpm_changes: list[dict[str, Any]],
    hfa_words: list[dict[str, Any]],
    is_triplet: bool | None = None,
    sync_shift_ms: float = 0.0,
    gt_notes: list[dict[str, Any]] | None = None,
    style_vec: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract the complete V7 BeatMoraFormer multimodal tensor package for one song."""
    wav_dk_44, _ = librosa.load(str(dk_path), sr=gse.sr, mono=True)
    wav_ha_44 = None
    if ha_path is not None and ha_path.exists():
        wav_ha_44, _ = librosa.load(str(ha_path), sr=gse.sr, mono=True)
        L = min(len(wav_dk_44), len(wav_ha_44))
        wav_dk_44, wav_ha_44 = wav_dk_44[:L], wav_ha_44[:L]

    # Optional sync rectification for training tracks (shifts audio sampling onto exact GT beat grid!)
    if abs(sync_shift_ms) >= 3.0:
        wav_dk_44 = align_waveform_to_vocal_timeline(wav_dk_44, gse.sr, sync_shift_ms, target_len=len(wav_dk_44))
        if wav_ha_44 is not None:
            wav_ha_44 = align_waveform_to_vocal_timeline(wav_ha_44, gse.sr, sync_shift_ms, target_len=len(wav_ha_44))

    audio_dur_sec = len(wav_dk_44) / float(gse.sr)

    # 1. Detect triplet vs duple if not specified, then build canonical beat-grid lattice!
    if is_triplet is None:
        # Quick probe with pre-pass or default from GT/bpm
        grid_tmp = build_beat_grid_slots(bpm_changes, audio_dur_sec, is_triplet=False)
        res_tmp = gse.extract_full_song_curves_and_slot_probs(wav_dk_44, wav_ha_44)
        ac_probe = sum(res_tmp["soft_bd"].values()) * (6.0 / max(1, len(res_tmp["soft_bd"])))
        is_triplet = detect_is_triplet_from_soft_bd(ac_probe, bpm_changes, gse.timestep)

    grid = build_beat_grid_slots(bpm_changes, audio_dur_sec, is_triplet=bool(is_triplet))
    slot_s_ms = grid["slot_starts_ms"]
    slot_e_ms = grid["slot_ends_ms"]
    slot_s_sec = slot_s_ms / 1000.0
    slot_e_sec = slot_e_ms / 1000.0
    slot_beats = grid["slot_beats"]
    slot_bpms = grid["slot_bpms"]
    sub_div = int(grid["sub_div"])
    G = len(slot_s_ms)

    # 2. Extract un-truncated V6 GAME-{S, M, L} continuous soft boundaries + beat-slot 257-bin pitch posteriors!
    game_res = gse.extract_full_song_curves_and_slot_probs(
        wav_dk_44, wav_ha_44, slot_starts_sec=slot_s_sec, slot_ends_sec=slot_e_sec,
    )
    soft_bd = game_res["soft_bd"]
    t_game = game_res["t_frames"]
    slot_probs_sz = game_res["slot_probs_by_sz"]
    ext_keys = list(gse.models.keys())
    ks, km, kl = ext_keys[0], ext_keys[min(1, len(ext_keys) - 1)], ext_keys[min(2, len(ext_keys) - 1)]

    # Estimate tuning offset on instrumental (if available) & singer intonation on sustained active slots
    inst_tune_st = 0.0
    has_inst = 0.0
    if inst_wav_16k is not None and len(inst_wav_16k) >= CQT_SR:
        has_inst = 1.0
        if abs(sync_shift_ms) >= 3.0:
            inst_wav_16k = align_waveform_to_vocal_timeline(inst_wav_16k, CQT_SR, sync_shift_ms, target_len=len(inst_wav_16k))
        try:
            t_est = float(librosa.estimate_tuning(y=inst_wav_16k.astype(np.float32), sr=CQT_SR, bins_per_octave=36))
            if np.isfinite(t_est):
                inst_tune_st = float(np.clip(t_est, -0.5, 0.5))
        except Exception:
            inst_tune_st = 0.0

    # Fold 257-bin S/M/L slot pitch posteriors onto exact 60 semitones (MIDI 36..95)
    game_pitch = np.zeros((G, 3, N_PITCH), dtype=np.float32)
    for si, sk in enumerate((ks, km, kl)):
        game_pitch[:, si, :] = fold_257_to_semitone_probs(slot_probs_sz[sk], midi_min=MIDI_MIN, n_pitch=N_PITCH)

    # 3. Compute 3-stem GPU 36-bpo HCQT at 100 fps (tuning-locked!)
    wav_dk_16 = librosa.resample(wav_dk_44, orig_sr=gse.sr, target_sr=CQT_SR).astype(np.float32)
    dk_h1, dk_h23 = cqt_gpu.compute_hcqt(wav_dk_16, tune_st=inst_tune_st)

    if resid_wav_16k is not None and len(resid_wav_16k) >= CQT_SR // 2:
        if abs(sync_shift_ms) >= 3.0:
            resid_wav_16k = align_waveform_to_vocal_timeline(resid_wav_16k, CQT_SR, sync_shift_ms, target_len=len(resid_wav_16k))
        res_h1, _ = cqt_gpu.compute_hcqt(resid_wav_16k, tune_st=inst_tune_st)
    else:
        res_h1 = np.zeros_like(dk_h1)

    if has_inst > 0.5 and inst_wav_16k is not None:
        inst_h1, _ = cqt_gpu.compute_hcqt(inst_wav_16k, tune_st=inst_tune_st)
    else:
        inst_h1 = np.zeros_like(dk_h1)

    # Prefix sums for O(1) slot sub-slice pooling!
    cqt_fsec = CQT_HOP / float(CQT_SR)  # 0.01s
    def _csum(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((arr.shape[0], 1), dtype=np.float64), np.cumsum(arr, axis=1, dtype=np.float64)], axis=1)

    cs_dk1, cs_dk23, cs_res, cs_inst = _csum(dk_h1), _csum(dk_h23), _csum(res_h1), _csum(inst_h1)
    T_cqt = dk_h1.shape[1]

    def _mean_win(cs: np.ndarray, t0: float, t1: float) -> np.ndarray:
        f0 = int(np.clip(round(t0 / cqt_fsec), 0, max(0, T_cqt - 1)))
        f1 = int(np.clip(round(t1 / cqt_fsec), f0 + 1, T_cqt))
        return ((cs[:, f1] - cs[:, f0]) / max(1, f1 - f0)).astype(np.float32)

    hcqt = np.zeros((G, 12, N_CQT_BINS), dtype=np.float32)
    for g in range(G):
        st, en = float(slot_s_sec[g]), float(slot_e_sec[g])
        dur = max(0.02, en - st)
        mid = 0.5 * (st + en)
        # 4 temporal sub-slices capturing pre-beat scoop, early attack, settled core, and tail!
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
        if has_inst > 0.5:
            hcqt[g, 10] = _mean_win(cs_inst, st, en)
            hcqt[g, 11] = _mean_win(cs_inst, mid - 4.0, mid + 4.0)

    # 4. Vocal RMS at 100fps (10ms) + HubertFA phonetic curves
    rms_all = librosa.feature.rms(y=wav_dk_16, frame_length=320, hop_length=CQT_HOP)[0].astype(np.float64)
    song_ref_rms = float(np.percentile(rms_all[rms_all > 1e-5], 95)) if np.any(rms_all > 1e-5) else 1.0
    rms_db = np.clip(20.0 * np.log10(rms_all / (song_ref_rms + 1e-8) + 1e-8), -45.0, 6.0) / 20.0

    ph_cls, ph_edge, hfa_fsec = _extract_hfa_phonetic_curves(hfa_aligner, dk_path, audio_dur_sec)
    # Shift HFA words by -sync_shift_ms if training track was sync-rectified
    sh_s = sync_shift_ms / 1000.0
    v_starts = np.array([float(w["vowel_start"]) - sh_s for w in hfa_words], dtype=np.float64) if hfa_words else np.zeros((0,))
    v_ends = np.array([float(w["vowel_end"]) - sh_s for w in hfa_words], dtype=np.float64) if hfa_words else np.zeros((0,))

    # 5. Assemble [G, 38] rich per-slot scalar features!
    slot_feats = np.zeros((G, 38), dtype=np.float32)
    bd_keys = [f"{sz}_{v}" for sz in (ks, km, kl) for v in ("dk", "ha")]
    bd_arrs = [soft_bd[k] if k in soft_bd else soft_bd[f"{k.split('_')[0]}_dk"] for k in bd_keys]

    for g in range(G):
        st, en = float(slot_s_sec[g]), float(slot_e_sec[g])
        dur = max(0.02, en - st)
        # [0..11]: 6 continuous GAME soft_bd (onset window & interior body window)
        fa0 = int(np.clip(round((st - 0.28 * dur) / gse.timestep), 0, t_game - 1))
        fa1 = int(np.clip(round((st + 0.28 * dur) / gse.timestep), fa0 + 1, t_game))
        fb0 = int(np.clip(round((st + 0.28 * dur) / gse.timestep), 0, t_game - 1))
        fb1 = int(np.clip(round((st + 0.72 * dur) / gse.timestep), fb0 + 1, t_game))
        for ki, arr in enumerate(bd_arrs):
            slot_feats[g, ki] = float(arr[fa0:fa1].max())
            slot_feats[g, 6 + ki] = float(arr[fb0:fb1].max())

        # [12..15]: GAME integrated voicing mass per scale + fused pitch entropy
        pf_s, pf_m, pf_l = slot_probs_sz[ks][g], slot_probs_sz[km][g], slot_probs_sz[kl][g]
        ds = decode_fused_pitch_probs(pf_s)
        dm = decode_fused_pitch_probs(pf_m)
        dl = decode_fused_pitch_probs(pf_l)
        df = decode_fused_pitch_probs((pf_s + pf_m + pf_l) / 3.0)
        slot_feats[g, 12] = ds["voicing_mass"]
        slot_feats[g, 13] = dm["voicing_mass"]
        slot_feats[g, 14] = dl["voicing_mass"]
        slot_feats[g, 15] = min(5.0, df["entropy"]) / 5.0

        # [16..21]: Vocal RMS mean, slope, and 4 sub-slices
        r0 = int(np.clip(round(st / cqt_fsec), 0, max(0, len(rms_db) - 1)))
        r1 = int(np.clip(round(en / cqt_fsec), r0 + 1, len(rms_db)))
        rseg = rms_db[r0:r1]
        slot_feats[g, 16] = float(rseg.mean())
        idx4 = np.linspace(0, len(rseg) - 1, 4)
        r4 = np.interp(idx4, np.arange(len(rseg)), rseg)
        slot_feats[g, 17] = float(r4[-1] - r4[0])
        slot_feats[g, 18:22] = r4.astype(np.float32)

        # [22..29]: HubertFA phonetic curves + smooth mora onset/end densities
        if len(ph_edge) > 1:
            ha0 = int(np.clip(round((st - 0.25 * dur + sh_s) / hfa_fsec), 0, len(ph_edge) - 1))
            ha1 = int(np.clip(round((st + 0.25 * dur + sh_s) / hfa_fsec), ha0 + 1, len(ph_edge)))
            hb0 = int(np.clip(round((st + sh_s) / hfa_fsec), 0, len(ph_edge) - 1))
            hb1 = int(np.clip(round((en + sh_s) / hfa_fsec), hb0 + 1, len(ph_edge)))
            slot_feats[g, 22] = float(ph_edge[ha0:ha1].max())
            slot_feats[g, 23] = float(ph_edge[hb0:hb1].mean())
            slot_feats[g, 24] = float(ph_cls[1, hb0:hb1].mean() + ph_cls[2, hb0:hb1].mean())  # vowel+nasal
            slot_feats[g, 25] = float(ph_cls[3, hb0:hb1].mean())  # consonant
            slot_feats[g, 26] = float(ph_cls[0, hb0:hb1].mean())  # SP/AP silence
            slot_feats[g, 27] = float(ph_cls[0, max(hb0, hb1 - 2) : hb1].mean())  # tail silence
        if len(v_starts) > 0:
            d_on = np.min(np.abs(v_starts - st)) / dur
            d_en = np.min(np.abs(v_ends - en)) / dur
            slot_feats[g, 28] = math.exp(-0.5 * (d_on / 0.45) ** 2)
            slot_feats[g, 29] = math.exp(-0.5 * (d_en / 0.45) ** 2)

        # [30..37]: Musical beat-grid phase & global indicators
        b = float(slot_beats[g])
        slot_feats[g, 30] = math.sin(2.0 * math.pi * (b % 4.0) / 4.0)
        slot_feats[g, 31] = math.cos(2.0 * math.pi * (b % 4.0) / 4.0)
        slot_feats[g, 32] = math.sin(2.0 * math.pi * (b % 1.0))
        slot_feats[g, 33] = math.cos(2.0 * math.pi * (b % 1.0))
        slot_feats[g, 34] = 1.0 if (int(grid["slot_sub_idx"][g]) == 0) else 0.0
        slot_feats[g, 35] = float(np.clip((float(slot_bpms[g]) - 140.0) / 60.0, -2.0, 2.0))
        slot_feats[g, 36] = 1.0 if is_triplet else 0.0
        slot_feats[g, 37] = has_inst

    # 6. Per-mora linguistic & timing table [M, 14] (with continuous slot coordinates!)
    M = len(hfa_words)
    mora_feats = np.zeros((M, 14), dtype=np.float32)
    if M > 0 and G > 0:
        slot_mids = 0.5 * (slot_s_sec + slot_e_sec)
        for m_idx, w in enumerate(hfa_words):
            prev_w = hfa_words[m_idx - 1] if m_idx > 0 else None
            vs = float(w["vowel_start"]) - sh_s
            ve = float(w["vowel_end"]) - sh_s
            ws = float(w["start"]) - sh_s
            we = float(w["end"]) - sh_s
            # Continuous slot coordinate via linear interpolation on slot_s_sec
            sf_vs = float(np.interp(vs, slot_s_sec, np.arange(G, dtype=np.float64)))
            sf_ve = float(np.interp(ve, slot_e_sec, np.arange(G, dtype=np.float64)))
            kana = str(w.get("kana") or "")
            mora_feats[m_idx, 0] = sf_vs
            mora_feats[m_idx, 1] = sf_ve
            mora_feats[m_idx, 2] = float(np.clip(sf_ve - sf_vs, 0.0, 16.0))
            mora_feats[m_idx, 3] = 1.0 if is_diphthong_tail_mora(w, prev_w) else 0.0
            mora_feats[m_idx, 4] = 1.0 if kana in DEVOICED_CV_KANA else 0.0
            mora_feats[m_idx, 5] = 1.0 if w.get("prefix_sokuon") else 0.0
            mora_feats[m_idx, 6] = 1.0 if kana in ("ー", "〜", "～") else 0.0
            mora_feats[m_idx, 7] = 1.0 if kana in ("ん", "ン") else 0.0
            mora_feats[m_idx, 8] = 1.0 if (m_idx == 0 or w.get("line_idx") != prev_w.get("line_idx")) else 0.0
            mora_feats[m_idx, 9] = 1.0 if (m_idx == 0 or w.get("subline_idx") != prev_w.get("subline_idx")) else 0.0
            mora_feats[m_idx, 10] = float(np.clip(w.get("mismatch", 0.0), 0.0, 3.0))
            mora_feats[m_idx, 11] = float(np.clip((vs - ws) * 10.0, 0.0, 3.0))  # consonant lead (100ms units)
            next_ws = (float(hfa_words[m_idx + 1]["start"]) - sh_s) if m_idx + 1 < M else (we + 1.0)
            mora_feats[m_idx, 12] = float(np.clip((next_ws - we) * 2.0, -0.5, 4.0))  # post-mora gap
            mora_feats[m_idx, 13] = float(m_idx) / max(1.0, float(M - 1))

    # 7. Exact Beat-Lag Structural Repeats
    gp_mean = game_pitch.mean(axis=1)  # [G, 60]
    repeat_lags = compute_beat_lag_structure(gp_mean, slot_beats, hfa_words, slot_s_ms)

    out: dict[str, np.ndarray] = {
        "hcqt": hcqt.astype(np.float16),
        "game_pitch": game_pitch.astype(np.float16),
        "slot_feats": slot_feats.astype(np.float16),
        "mora_feats": mora_feats.astype(np.float32),
        "slot_starts_ms": slot_s_ms.astype(np.float32),
        "slot_ends_ms": slot_e_ms.astype(np.float32),
        "slot_beats": slot_beats.astype(np.float32),
        "slot_sub_idx": grid["slot_sub_idx"],
        "sub_div": grid["sub_div"],
        "repeat_lags": repeat_lags,
        "inst_tune_st": np.array(inst_tune_st, dtype=np.float32),
    }

    # 8. Ground-Truth Grid-Slot Targets (for training / val evaluation!)
    if gt_notes is not None and G > 0:
        y_state = np.zeros(G, dtype=np.int8)      # 0=REST, 1=ATTACK_ONSET, 2=HOLD_ONSET, 3=SUSTAIN
        y_pitch = np.full(G, -100, dtype=np.int16)
        y_mora_cnt = np.full(G, -100, dtype=np.int8)  # 0=hold, 1=1-mora, 2=2+mora on onset slots
        spans: list[tuple[int, int, int, int]] = []

        n_hold = 0
        n_diph_merge = 0
        n_att = 0
        for n in gt_notes:
            st_ms = float(n["audio_start_ms"])
            en_ms = float(n["audio_end_ms"])
            mi = int(round(float(n["midi"])))
            p_cls = mi - MIDI_MIN
            if not (0 <= p_cls < N_PITCH) or en_ms <= st_ms + 15.0:
                continue
            g0 = int(np.argmin(np.abs(slot_s_ms - st_ms)))
            g1 = int(np.argmin(np.abs(slot_e_ms - en_ms))) + 1
            g1 = max(g0 + 1, min(G, g1))
            # Guard against overwriting an earlier note onset if two notes fell on same slot
            if y_state[g0] in (1, 2) and g0 + 1 < g1:
                g0 += 1
            is_hold = (n.get("lyric_kind") == "hold") or (not str(n.get("sung_text") or "").strip())
            sung = str(n.get("sung_text") or "").strip()
            # Count moras in sung text (ignoring small っ/ゃ/ゅ/ょ modifiers)
            mora_len = sum(1 for ch in sung if ch not in "っッゃゅょャュョぁぃぅぇぉァィゥェォ")
            if is_hold:
                mc = 0
                n_hold += 1
                y_state[g0] = 2
            else:
                n_att += 1
                if mora_len >= 2:
                    mc = 2
                    n_diph_merge += 1
                else:
                    mc = 1
                y_state[g0] = 1
            y_mora_cnt[g0] = mc
            for g in range(g0 + 1, g1):
                if y_state[g] == 0:
                    y_state[g] = 3
            y_pitch[g0:g1] = p_cls
            spans.append((g0, g1, p_cls, mc))

        out["y_state"] = y_state
        out["y_pitch"] = y_pitch
        out["y_mora_cnt"] = y_mora_cnt
        out["y_spans"] = np.array(spans, dtype=np.int32) if spans else np.zeros((0, 4), dtype=np.int32)
        if style_vec is None:
            tot_n = max(1, n_hold + n_att)
            rest_frac = float((y_state == 0).mean())
            style_vec = np.array([n_hold / tot_n, n_diph_merge / max(1, n_att), rest_frac, 0.0], dtype=np.float32)
        out["style_vec"] = style_vec.astype(np.float32)

    return out
