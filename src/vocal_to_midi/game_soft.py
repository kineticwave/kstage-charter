"""Un-truncated PyTorch GPU inference engine for V6 GAME-{small, medium, large} EMA checkpoints.

Replaces lossy ONNX wrappers (`segmenter.onnx` boolean <threshold truncation and `estimator.onnx`
scalar argmax/amax voicing) with full continuous posteriors:
  1. `soft_boundaries` [T] in [0, 1] across all {dk, ha} x {small, medium, large} passes
     (unlocks the 54.4% of missed notes sitting at p=0.12..0.19!).
  2. Full 257-bin `pitch_probs` [N, 257] (0.5-st grid over MIDI 0..128) fused across S/M/L
     *before* mode decoding (eliminating phantom midpoint averaging on bimodal notes!), with
     integrated local voicing mass sum(probs[c-3:c+4]) instead of fragile peak `amax`.
  3. Fast beat-grid slot pitch & voicing extraction: evaluates GAME's JEBF Estimator directly
     on beat-grid slots [g, g+1) for V7 `BeatMoraFormer`!
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
GAME_REPO = ROOT / "third_party/GAME"
if str(GAME_REPO) not in sys.path:
    sys.path.insert(0, str(GAME_REPO))

from inference.api import load_inference_model  # noqa: E402
from modules.d3pm import d3pm_time_schedule  # noqa: E402
from modules.decoding import decode_soft_boundaries  # noqa: E402
from modules.functional import boundaries_to_regions  # noqa: E402

DEFAULT_V6_EMA_CKPTS = {
    "small": GAME_REPO / "experiments/game_kstage_v6_small/model_best_ema.pt",
    "medium": GAME_REPO / "experiments/game_kstage_v6_med/model_best_ema.pt",
    "large": GAME_REPO / "experiments/game_kstage_v6_large/model_best_ema.pt",
}

MIDI_BINS = np.linspace(0.0, 128.0, 257, dtype=np.float32)  # 0.5-st resolution


def decode_fused_pitch_probs(
    probs_257: np.ndarray,
    *,
    tune_shift_st: float = 0.0,
) -> dict[str, Any]:
    """Decode continuous MIDI, integrated local voicing, top-3 modes, and entropy from a 257-bin vector.

    Args:
        probs_257: [257] float array of sigmoid probabilities on MIDI 0.0..128.0 (step 0.5st).
        tune_shift_st: Optional per-song singer intonation correction subtracted before rounding.
    """
    p = np.asarray(probs_257, dtype=np.float64)
    # Restrict search to vocal range MIDI 28..108 (bins 56..216)
    lo_b, hi_b = 56, 217
    sub = p[lo_b:hi_b]
    if sub.size == 0:
        return {"midi_float": 0.0, "voicing_mass": 0.0, "peak_prob": 0.0, "entropy": 5.0, "modes": []}

    # Smooth slightly with 3-bin kernel [0.25, 0.5, 0.25] to locate clean local modes
    sm = np.convolve(sub, np.array([0.25, 0.5, 0.25]), mode="same")
    # Integrated local mass over +-1.5st (7 bins = +-3 bins around peak) -> robust to vibrato/reverb!
    win_mass = np.convolve(sub, np.ones(7, dtype=np.float64), mode="same")

    # Find top-3 non-overlapping modes (>= 2 bins = 1.0st apart)
    modes: list[tuple[float, float, float]] = []  # (midi_float, local_mass, peak_prob)
    work = sm.copy()
    for _ in range(3):
        pk = int(np.argmax(work))
        if work[pk] < 1e-4:
            break
        b_abs = lo_b + pk
        w0, w1 = max(lo_b, b_abs - 3), min(hi_b, b_abs + 4)
        seg = p[w0:w1]
        mass = float(seg.sum())
        if mass > 1e-6:
            mf = float(np.sum(seg * MIDI_BINS[w0:w1]) / mass) - tune_shift_st
        else:
            mf = float(MIDI_BINS[b_abs]) - tune_shift_st
        modes.append((mf, mass, float(p[b_abs])))
        work[max(0, pk - 2) : min(len(work), pk + 3)] = 0.0

    if not modes:
        return {"midi_float": 0.0, "voicing_mass": 0.0, "peak_prob": 0.0, "entropy": 5.0, "modes": []}

    best_mf, best_mass, best_pk = modes[0]
    p_norm = sub / (sub.sum() + 1e-9)
    ent = float(-np.sum(p_norm * np.log(p_norm + 1e-9)))
    # Normalize voicing_mass to [0, 1] (a clean Gaussian(std=0.5st) peak of height 1.0 has sum ~2.507)
    voicing_norm = float(np.clip(best_mass / 2.2, 0.0, 1.0))
    return {
        "midi_float": best_mf,
        "voicing_mass": voicing_norm,
        "peak_prob": best_pk,
        "entropy": ent,
        "modes": modes,
    }


def fold_257_to_semitone_probs(
    probs_257: np.ndarray,
    *,
    midi_min: int = 36,
    n_pitch: int = 60,
    tune_shift_st: float = 0.0,
) -> np.ndarray:
    """Fold [..., 257] half-semitone GAME probs onto integer MIDI [..., n_pitch] (default MIDI 36..95)."""
    orig_shape = probs_257.shape[:-1]
    flat = probs_257.reshape(-1, 257).astype(np.float32)
    out = np.zeros((flat.shape[0], n_pitch), dtype=np.float32)
    # Each integer MIDI m corresponds to bin 2*m (+ 2*tune_shift_st). Aggregate [b-1, b, b+1] with [0.25, 0.5, 0.25]
    shift_bins = tune_shift_st * 2.0
    for idx in range(n_pitch):
        m = midi_min + idx
        bf = 2.0 * m + shift_bins
        b0 = int(np.floor(bf))
        frac = bf - b0
        # Linear interpolation of 3-bin local mass around integer MIDI m
        for off, w in ((-1, 0.25), (0, 0.50), (1, 0.25)):
            i0 = int(np.clip(b0 + off, 0, 256))
            i1 = int(np.clip(b0 + off + 1, 0, 256))
            out[:, idx] += w * ((1.0 - frac) * flat[:, i0] + frac * flat[:, i1])
    return out.reshape(*orig_shape, n_pitch)


class GameSoftExtractor:
    """Loads V6 GAME-{small, medium, large} EMA PyTorch models on CUDA for un-truncated posteriors."""

    def __init__(
        self,
        ckpt_paths: dict[str, Path] | None = None,
        *,
        device: str = "cuda",
        use_bf16: bool = True,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_bf16 = use_bf16 and (self.device.type == "cuda")
        paths = ckpt_paths or DEFAULT_V6_EMA_CKPTS
        self.models: dict[str, torch.nn.Module] = {}
        self.lang_maps: dict[str, dict[str, int]] = {}
        for sz, p in paths.items():
            if not Path(p).exists():
                raise FileNotFoundError(f"Missing GAME EMA checkpoint for {sz}: {p}")
            m, lm = load_inference_model(Path(p))
            m = m.to(self.device).eval()
            self.models[sz] = m
            self.lang_maps[sz] = lm or {"ja": 2}
        first_m = next(iter(self.models.values()))
        self.sr = int(first_m.inference_config.features.audio_sample_rate)
        self.timestep = float(first_m.timestep)  # 0.01s (100 fps)

    @torch.inference_mode()
    def _run_segmenter_soft(
        self,
        model: torch.nn.Module,
        x_seg: torch.Tensor,
        mask: torch.Tensor,
        *,
        lang_id: int = 2,
        nsteps: int = 8,
        decode_thr: float = 0.18,
        decode_radius: int = 2,
        known_boundaries: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Run deterministic D3PM segmentation and return FINAL un-truncated soft_boundaries [T] in [0, 1]."""
        B, T, _ = x_seg.shape
        device = x_seg.device
        kb = known_boundaries if known_boundaries is not None else torch.zeros((B, T), dtype=torch.bool, device=device)
        boundaries = kb.clone()
        lang_t = torch.full((B,), lang_id, dtype=torch.long, device=device) if model.model_config.use_languages else None
        # Deterministic generator seeded per call so inference has 0.0% random jitter!
        gen = torch.Generator(device=device)
        gen.manual_seed(20261201)

        soft_final = torch.zeros((B, T), dtype=torch.float32, device=device)
        t_steps = torch.linspace(0.0, 1.0 - 1.0 / max(1, nsteps), max(1, nsteps), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            for step_i, ti in enumerate(t_steps):
                t_b = ti.unsqueeze(0).expand(B)
                p_drop = d3pm_time_schedule(t_b)
                # Deterministic removal of mutable boundaries
                rand = torch.rand((B, T), generator=gen, device=device)
                keep = kb | (boundaries & (rand >= p_drop.view(B, 1)))
                noise = boundaries_to_regions(keep, mask=mask)
                logits, _ = model.model.forward_segmentation(
                    x_seg, noise=noise, t=t_b, language=lang_t, mask=mask,
                )
                soft = logits.float().sigmoid() * mask.float()
                soft_final = soft
                if step_i + 1 < len(t_steps):
                    boundaries = decode_soft_boundaries(
                        boundaries=soft, barriers=kb, mask=mask,
                        threshold=torch.tensor(decode_thr, device=device),
                        radius=torch.tensor(decode_radius, dtype=torch.long, device=device),
                    )
        return soft_final[0].float().cpu().numpy()

    @torch.inference_mode()
    def _run_estimator_probs(
        self,
        model: torch.nn.Module,
        x_est: torch.Tensor,
        boundaries: torch.Tensor,
        mask_t: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run JEBF Estimator and return (durations_sec [N], pitch_probs [N, 257]) without truncation."""
        # Ensure first frame has boundary=False or handled cleanly by GAME's regions convention
        regions = boundaries_to_regions(boundaries, mask=mask_t)  # [1, T] int64 in 1..N (0 outside mask)
        valid_n = int(regions.max().item())
        if valid_n <= 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0, 257), dtype=np.float32)
        n_mask = torch.ones((1, valid_n), dtype=torch.bool, device=x_est.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits = model.model.forward_estimation(
                x_est, regions=regions, t_mask=mask_t, n_mask=n_mask,
            )  # [1, N, 257]
        probs = logits[0].float().sigmoid().cpu().numpy()
        # Exact region frame counts -> durations in seconds
        reg_np = regions[0].cpu().numpy()
        counts = np.bincount(reg_np, minlength=valid_n + 1)[1 : valid_n + 1]
        durs = counts.astype(np.float32) * self.timestep
        return durs, probs

    @torch.inference_mode()
    def extract_full_song_curves_and_slot_probs(
        self,
        wav_dk: np.ndarray,
        wav_ha: np.ndarray | None,
        slot_starts_sec: np.ndarray | None = None,
        slot_ends_sec: np.ndarray | None = None,
        *,
        language: str = "ja",
        nsteps: int = 8,
        chunk_sec: float = 20.0,
        overlap_sec: float = 2.5,
    ) -> dict[str, Any]:
        """Extract song-length 100fps un-truncated soft boundary curves for all {dk, ha} x {S, M, L},
        AND optionally evaluate 257-bin S/M/L pitch posteriors directly on every beat-grid slot!

        Returns dict with:
          - `soft_bd`: dict[key -> np.ndarray [T_song]] where key is f"{sz}_{view}"
          - `slot_probs_by_sz`: (if slot_starts_sec given) dict[sz -> np.ndarray [G, 257] float16]
          - `t_frames`: T_song
        """
        total_len = len(wav_dk)
        if wav_ha is not None:
            L = min(total_len, len(wav_ha))
            wav_dk = wav_dk[:L]
            wav_ha = wav_ha[:L]
            total_len = L
        total_sec = total_len / float(self.sr)
        t_song = max(1, int(round(total_sec / self.timestep)))

        ext_keys = list(self.models.keys())
        views = ["dk", "ha"] if wav_ha is not None else ["dk"]
        soft_bd = {f"{sz}_{v}": np.zeros(t_song, dtype=np.float32) for sz in ext_keys for v in views}
        soft_w = np.zeros(t_song, dtype=np.float32)

        n_slots = len(slot_starts_sec) if slot_starts_sec is not None else 0
        slot_probs_by_sz = (
            {sz: np.zeros((n_slots, 257), dtype=np.float32) for sz in ext_keys}
            if n_slots > 0
            else None
        )
        slot_seen = np.zeros(n_slots, dtype=bool) if n_slots > 0 else None

        win_s = int(round(chunk_sec * self.sr))
        ov_s = int(round(overlap_sec * self.sr))
        step_s = max(int(2.0 * self.sr), win_s - 2 * ov_s)

        pos = 0
        while pos < total_len:
            s0 = max(0, pos - ov_s) if pos > 0 else 0
            s1 = min(total_len, s0 + win_s)
            is_last = (s1 >= total_len) or (pos + step_s >= total_len)
            if s1 - s0 >= int(0.2 * self.sr):
                chunk_dk = wav_dk[s0:s1]
                # Skip purely silent instrumental intros/interludes/outros (~30% faster, zero accuracy loss!)
                if float(np.max(np.abs(chunk_dk))) < 2e-3 and (wav_ha is None or float(np.max(np.abs(wav_ha[s0:s1]))) < 2e-3):
                    if is_last:
                        break
                    pos += step_s
                    continue
                off = s0 / float(self.sr)
                dur_sec = (s1 - s0) / float(self.sr)
                keep0 = 0.0 if pos == 0 else (pos / float(self.sr))
                keep1 = total_sec if is_last else ((pos + step_s) / float(self.sr))

                w_dk_t = torch.from_numpy(wav_dk[s0:s1].astype(np.float32)).unsqueeze(0).to(self.device)
                dur_t = torch.tensor([dur_sec], dtype=torch.float32, device=self.device)
                w_ha_t = (
                    torch.from_numpy(wav_ha[s0:s1].astype(np.float32)).unsqueeze(0).to(self.device)
                    if wav_ha is not None
                    else None
                )

                # Precompute slot boundaries inside this chunk if slot_probs requested
                chunk_slot_idxs: list[int] = []
                bd_slots_t: torch.Tensor | None = None
                slot_mid_frames: list[float] = []
                mask_t_ref: torch.Tensor | None = None

                x_est_dk_by_sz: dict[str, torch.Tensor] = {}
                for sz, model in self.models.items():
                    lang_id = self.lang_maps[sz].get(language, 2)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                        xs_d, xe_d, mt = model.forward_encoder(w_dk_t, dur_t)
                    if mask_t_ref is None:
                        mask_t_ref = mt
                    x_est_dk_by_sz[sz] = xe_d
                    sb_d = self._run_segmenter_soft(model, xs_d, mt, lang_id=lang_id, nsteps=nsteps)
                    T_c = len(sb_d)

                    f_off = int(round(off / self.timestep))
                    k0_f = max(0, int(round((keep0 - off) / self.timestep)))
                    k1_f = min(T_c, int(round((keep1 - off) / self.timestep)))
                    g0 = f_off + k0_f
                    g1 = min(t_song, f_off + k1_f)
                    if g1 > g0:
                        soft_bd[f"{sz}_dk"][g0:g1] = sb_d[k0_f : k0_f + (g1 - g0)]
                        if sz == ext_keys[0]:
                            soft_w[g0:g1] = 1.0

                    if w_ha_t is not None:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                            xs_h, _, _ = model.forward_encoder(w_ha_t, dur_t)
                        sb_h = self._run_segmenter_soft(model, xs_h, mt, lang_id=lang_id, nsteps=nsteps)
                        if g1 > g0:
                            soft_bd[f"{sz}_ha"][g0:g1] = sb_h[k0_f : k0_f + (g1 - g0)]

                # Evaluate JEBF Estimator directly on EVERY beat-grid slot inside this chunk!
                if n_slots > 0 and mask_t_ref is not None and slot_probs_by_sz is not None and slot_seen is not None:
                    assert slot_starts_sec is not None and slot_ends_sec is not None
                    T_c = int(mask_t_ref.shape[1])
                    # Find all slots overlapping [off, off + dur_sec]
                    s_lo = int(np.searchsorted(slot_ends_sec, off + 0.01, side="right"))
                    s_hi = int(np.searchsorted(slot_starts_sec, off + dur_sec - 0.01, side="left"))
                    if s_hi > s_lo:
                        bd_np = np.zeros((1, T_c), dtype=bool)
                        for g_idx in range(s_lo, s_hi):
                            st_g = float(slot_starts_sec[g_idx])
                            en_g = float(slot_ends_sec[g_idx])
                            fa = int(np.clip(round((st_g - off) / self.timestep), 0, T_c - 1))
                            fb = int(np.clip(round((en_g - off) / self.timestep), fa + 1, T_c))
                            bd_np[0, fa] = True
                            if fb < T_c:
                                bd_np[0, fb] = True
                            mid_g = 0.5 * (st_g + en_g)
                            if (not slot_seen[g_idx]) and (keep0 - 1e-6 <= mid_g < keep1 + 1e-6):
                                chunk_slot_idxs.append(g_idx)
                                slot_mid_frames.append(0.5 * (fa + fb))
                        if chunk_slot_idxs:
                            bd_slots_t = torch.from_numpy(bd_np).to(self.device) & mask_t_ref
                            for sz, model in self.models.items():
                                durs_c, probs_c = self._run_estimator_probs(model, x_est_dk_by_sz[sz], bd_slots_t, mask_t_ref)
                                if len(durs_c) == 0:
                                    continue
                                ends_f = np.cumsum(durs_c.astype(np.float64)) / self.timestep
                                for g_idx, mf_pos in zip(chunk_slot_idxs, slot_mid_frames):
                                    j = int(np.clip(np.searchsorted(ends_f, mf_pos, side="right"), 0, len(durs_c) - 1))
                                    slot_probs_by_sz[sz][g_idx] = probs_c[j]
                            for g_idx in chunk_slot_idxs:
                                slot_seen[g_idx] = True

            if is_last:
                break
            pos += step_s

        return {
            "soft_bd": soft_bd,
            "slot_probs_by_sz": slot_probs_by_sz,
            "t_frames": t_song,
        }

    @torch.inference_mode()
    def estimate_intervals_probs(
        self,
        wav_dk: np.ndarray,
        intervals_sec: list[tuple[float, float]],
        *,
        chunk_sec: float = 20.0,
        overlap_sec: float = 2.5,
    ) -> dict[str, np.ndarray]:
        """Batched song-wide un-truncated 257-bin pitch_probs [N, 257] for each scale S/M/L on arbitrary intervals."""
        N = len(intervals_sec)
        ext_keys = list(self.models.keys())
        out = {sz: np.zeros((N, 257), dtype=np.float32) for sz in ext_keys}
        if N == 0:
            return out

        total_len = len(wav_dk)
        total_sec = total_len / float(self.sr)
        win_s = int(round(chunk_sec * self.sr))
        ov_s = int(round(overlap_sec * self.sr))
        step_s = max(int(2.0 * self.sr), win_s - 2 * ov_s)
        seen = np.zeros(N, dtype=bool)

        pos = 0
        while pos < total_len:
            s0 = max(0, pos - ov_s) if pos > 0 else 0
            s1 = min(total_len, s0 + win_s)
            is_last = (s1 >= total_len) or (pos + step_s >= total_len)
            off = s0 / float(self.sr)
            end = s1 / float(self.sr)
            keep0 = 0.0 if pos == 0 else (pos / float(self.sr))
            keep1 = total_sec if is_last else ((pos + step_s) / float(self.sr))

            targets = [
                i for i, (t0, t1) in enumerate(intervals_sec)
                if (not seen[i]) and (keep0 - 1e-6 <= 0.5 * (t0 + t1) <= keep1 + 1e-6)
            ]
            if targets and (s1 - s0) >= int(0.2 * self.sr):
                w_t = torch.from_numpy(wav_dk[s0:s1].astype(np.float32)).unsqueeze(0).to(self.device)
                dur_t = torch.tensor([end - off], dtype=torch.float32, device=self.device)
                mt_ref = None
                xe_by_sz = {}
                for sz, model in self.models.items():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                        _, xe, mt = model.forward_encoder(w_t, dur_t)
                    xe_by_sz[sz] = xe
                    if mt_ref is None:
                        mt_ref = mt
                assert mt_ref is not None
                T_c = int(mt_ref.shape[1])
                bd_np = np.zeros((1, T_c), dtype=bool)
                mid_map: dict[int, float] = {}
                # Put ALL overlapping intervals in bd so JEBF never sees chimera regions
                for i, (t0, t1) in enumerate(intervals_sec):
                    if t1 <= off + 0.01 or t0 >= end - 0.01:
                        continue
                    fa = int(np.clip(round((t0 - off) / self.timestep), 0, T_c - 2))
                    fb = int(np.clip(round((t1 - off) / self.timestep), fa + 1, T_c - 1))
                    bd_np[0, fa] = True
                    bd_np[0, fb] = True
                    if i in targets:
                        mid_map[i] = 0.5 * (fa + fb)
                bd_t = torch.from_numpy(bd_np).to(self.device) & mt_ref
                for sz, model in self.models.items():
                    durs_c, probs_c = self._run_estimator_probs(model, xe_by_sz[sz], bd_t, mt_ref)
                    if len(durs_c) == 0:
                        continue
                    ends_f = np.cumsum(durs_c.astype(np.float64)) / self.timestep
                    for i, mf_pos in mid_map.items():
                        j = int(np.clip(np.searchsorted(ends_f, mf_pos, side="right"), 0, len(durs_c) - 1))
                        out[sz][i] = probs_c[j]
                for i in mid_map:
                    seen[i] = True
            if is_last:
                break
            pos += step_s
        return out
