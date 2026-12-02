"""V7 / V7.1 Production Inference Pipeline: BeatMoraFormer + V6.5 Soft GAME Span Pitch + Bayesian Structural Consensus.

Clean, modular end-to-end beat-grid native transcription:
  1. Single-pass PyTorch bf16 GameSoftExtractor (V6 S+M+L un-truncated soft_bd + 257-bin slot pitch probs)
     + HubertFA phonetic curves + GPU 36-bpo 3-stem HCQT (512ms V7.0 and/or 96ms/192ms sharp V7.1).
  2. Multi-seed BeatMoraFormer inference with 4-key pitch-equivariant TTA.
  3. Calibrated Beat-Grid 4-State Viterbi decoding + Soft Off-Lyric Gate (when lyrics provided)
     + Exact Global Monotonic Lyric DP (`align_lyrics_to_notes_dp` -> 100.0% lyric coverage!).
  4. Vectorized Span Pitch Head scoring fused with V6.5 Soft GAME Span Pitch (`estimate_intervals_probs`
     + per-song singer intonation shift calibration).
  5. Bayesian Soft Structural Pitch Consensus across repeated Verse/Chorus sections on calibrated `span_probs`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from vocal_to_midi.align_ja import HubertFAJapaneseAligner
from vocal_to_midi.beat_mora_features import (
    CQT_HOP,
    CQT_SR,
    MIDI_MIN,
    N_CQT_BINS,
    N_PITCH,
    GpuCqt36,
    extract_beat_mora_song_tensors,
)
from vocal_to_midi.beat_mora_former import BeatMoraFormer, load_beat_mora_ensemble
from vocal_to_midi.game_soft import GameSoftExtractor, decode_fused_pitch_probs, fold_257_to_semitone_probs
from vocal_to_midi.lyric_align_dp import merge_same_pitch_holds
from vocal_to_midi.quantize import _get_seg_beat
from vocal_to_midi.semi_markov_decoder import SemiMarkovConfig, decode_beat_mora_semi_markov, run_beat_mora_tta
from vocal_to_midi.structure import StructureConfig, _find_repeated_note_pairs


@dataclass(frozen=True)
class V7DecodeConfig:
    w_v71: float = 0.65
    attack_bonus: float = -0.90
    hold_insert_bias: float = 0.20
    rest_bias: float = 0.70
    sustain_bias: float = 0.0
    same_pitch_hold_pen: float = 2.0
    off_lyric_pen: float = 6.0
    off_lyric_dist_sec: float = 0.35
    tta_shifts: tuple[int, ...] = (0, 3, -3, 6)
    style_vec: tuple[float, float, float, float] = (0.035, 0.028, 0.35, 1.0)
    game_span_weight: float = 0.20
    use_intonation_shift: bool = True
    bayesian_struct_beta: float = 0.28
    bayesian_struct_max_conf: float = 0.90


def apply_off_lyric_gate(
    state_probs: np.ndarray,
    slot_starts_ms: np.ndarray,
    hfa_words: list[dict[str, Any]] | None,
    *,
    dist_sec: float = 0.35,
    pen: float = 6.0,
) -> np.ndarray:
    """Dampen ATTACK/HOLD probabilities on beat slots far outside any aligned lyric mora span."""
    if not hfa_words or pen <= 0.0 or len(state_probs) == 0:
        return state_probs
    s_sec = slot_starts_ms.astype(np.float64) / 1000.0
    ws = np.array([float(w["start"]) for w in hfa_words], dtype=np.float64)
    we = np.array([float(w["end"]) for w in hfa_words], dtype=np.float64)
    dist = np.min(np.maximum(0.0, np.maximum(ws[None, :] - s_sec[:, None], s_sec[:, None] - we[None, :])), axis=1)
    far = dist > dist_sec
    if not np.any(far):
        return state_probs
    sp = state_probs.copy()
    scale = float(np.exp(-pen))
    sp[far, 1] *= scale
    sp[far, 2] *= scale
    sp[far] /= np.maximum(1e-8, sp[far].sum(axis=-1, keepdims=True))
    return sp


def _shift_pitch_dist(p: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return p
    out = np.full_like(p, 1e-4)
    if shift > 0:
        out[shift:] = p[:-shift]
    else:
        out[:shift] = p[-shift:]
    return out


def fuse_span_pitch_and_bayesian_structure(
    notes: list[dict[str, Any]],
    bpm_changes: list[dict[str, Any]],
    *,
    game_probs_257_by_sz: dict[str, np.ndarray] | None = None,
    game_weight: float = 0.30,
    use_intonation_shift: bool = True,
    bayesian_beta: float = 0.35,
    bayesian_max_conf: float = 0.88,
    has_lyrics: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fuse BeatMoraFormer `span_probs` with V6.5 Soft GAME Span Pitch (+ singer intonation calibration),
    then apply Bayesian Soft Structural Pitch Consensus across repeated Verse/Chorus sections!
    """
    out = copy.deepcopy(notes)
    N = len(out)
    if N == 0:
        return out, {"game_changed": 0, "struct_changed": 0, "singer_shift_st": 0.0}

    # 1) Optional V6.5 Soft GAME Span Pitch Fusion
    singer_shift_st = 0.0
    game_60: np.ndarray | None = None
    if game_probs_257_by_sz is not None and game_weight > 0.0:
        sz_keys = sorted(
            game_probs_257_by_sz.keys(),
            key=lambda k: 0 if "s" in k.lower() else (1 if "m" in k.lower() else 2),
        )
        ws = (0.25, 0.35, 0.40)[: len(sz_keys)]
        w_sum = sum(ws) or 1.0
        f257 = np.zeros((N, 257), dtype=np.float64)
        for k, w in zip(sz_keys, ws):
            f257 += (w / w_sum) * game_probs_257_by_sz[k].astype(np.float64)

        if use_intonation_shift:
            offs = []
            for i, n in enumerate(out):
                if float(n["duration_ms"]) >= 220.0:
                    d = decode_fused_pitch_probs(f257[i])
                    if d["voicing_mass"] >= 0.45 and d["entropy"] <= 3.6:
                        offs.append(d["midi_float"] - round(d["midi_float"]))
            if len(offs) >= 15:
                raw_sh = float(np.median(offs))
                if abs(raw_sh) >= 0.02:
                    singer_shift_st = float(np.clip(raw_sh, -0.35, 0.35))
        if abs(singer_shift_st) >= 0.02:
            grid = np.arange(257, dtype=np.float64)
            src_x = grid + 2.0 * singer_shift_st
            f257 = np.array([np.interp(src_x, grid, row, left=0.0, right=0.0) for row in f257], dtype=np.float64)
        game_60 = fold_257_to_semitone_probs(f257.astype(np.float32), midi_min=MIDI_MIN, n_pitch=N_PITCH)

    fused_p: list[np.ndarray] = []
    game_changed = 0
    for i, n in enumerate(out):
        vp = n.get("_span_probs")
        if vp is None:
            vp = np.full(N_PITCH, 1e-4, dtype=np.float64)
            cls_i = int(np.clip(int(n["midi"]) - MIDI_MIN, 0, N_PITCH - 1))
            vp[cls_i] = 1.0
        else:
            vp = np.asarray(vp, dtype=np.float64)
        vp = vp / (float(vp.sum()) + 1e-8)

        if game_60 is not None and game_weight > 0.0:
            gp = game_60[i].astype(np.float64)
            if float(gp.sum()) >= 0.05:
                gp = gp / (float(gp.sum()) + 1e-8)
                lc = (1.0 - game_weight) * np.log(np.clip(vp, 1e-4, 1.0)) + game_weight * np.log(np.clip(gp, 1e-4, 1.0))
                lc -= float(lc.max())
                pc = np.exp(lc)
                pc /= float(pc.sum()) + 1e-8
            else:
                pc = vp
        else:
            pc = vp
        if MIDI_MIN + int(np.argmax(pc)) != int(n["midi"]):
            game_changed += 1
        fused_p.append(pc)
        # Update midi_float before structural pair discovery
        p_cls = int(np.argmax(pc))
        lo_p, hi_p = max(0, p_cls - 1), min(N_PITCH, p_cls + 2)
        sub_p = pc[lo_p:hi_p]
        n["midi"] = MIDI_MIN + p_cls
        n["midi_float"] = round(float(np.sum(sub_p * (MIDI_MIN + np.arange(lo_p, hi_p))) / (sub_p.sum() + 1e-8)), 4)
        n["pitch_conf"] = round(float(pc[p_cls]), 4)

    # 2) Bayesian Soft Structural Pitch Consensus across repeated sections
    struct_changed = 0
    if bayesian_beta > 0.0 and N >= 12 and bpm_changes:
        beats = np.array([_get_seg_beat(float(n["audio_start_ms"]), bpm_changes)[0] for n in out], dtype=np.float64)
        mfs = np.array([float(n["midi_float"]) for n in out], dtype=np.float64)
        pairs = _find_repeated_note_pairs(beats, mfs, StructureConfig())
        adj: list[list[tuple[int, int]]] = [[] for _ in range(N)]
        for i, j, sh in pairs:
            adj[i].append((j, -int(sh)))
            adj[j].append((i, int(sh)))

        for i, n in enumerate(out):
            pc = fused_p[i]
            if adj[i] and float(pc.max()) <= bayesian_max_conf:
                lp_part = np.zeros(N_PITCH, dtype=np.float64)
                for j, sh in adj[i]:
                    lp_part += np.log(np.clip(_shift_pitch_dist(fused_p[j], sh), 1e-4, 1.0))
                lp_part /= float(len(adj[i]))
                w = bayesian_beta * min(1.5, 0.7 + 0.3 * len(adj[i]))
                lc = (1.0 - w) * np.log(np.clip(pc, 1e-4, 1.0)) + w * lp_part
                lc -= float(lc.max())
                p_new = np.exp(lc)
                p_new /= float(p_new.sum()) + 1e-8
                p_cls = int(np.argmax(p_new))
                new_mi = MIDI_MIN + p_cls
                if new_mi != int(n["midi"]):
                    struct_changed += 1
                    lo_p, hi_p = max(0, p_cls - 1), min(N_PITCH, p_cls + 2)
                    sub_p = p_new[lo_p:hi_p]
                    n["midi"] = new_mi
                    n["midi_float"] = round(float(np.sum(sub_p * (MIDI_MIN + np.arange(lo_p, hi_p))) / (sub_p.sum() + 1e-8)), 4)
                    n["pitch_conf"] = round(float(p_new[p_cls]), 4)

    for n in out:
        n.pop("_span_probs", None)

    if has_lyrics:
        out = merge_same_pitch_holds(out)
    else:
        merged: list[dict[str, Any]] = [out[0]]
        for n in out[1:]:
            prev = merged[-1]
            gap = float(n["audio_start_ms"]) - float(prev["audio_end_ms"])
            if n.get("lyric_kind") == "hold" and int(n["midi"]) == int(prev["midi"]) and gap <= 150.0:
                prev["audio_end_ms"] = round(max(float(prev["audio_end_ms"]), float(n["audio_end_ms"])), 2)
                prev["duration_ms"] = round(float(prev["audio_end_ms"]) - float(prev["audio_start_ms"]), 2)
            else:
                merged.append(n)
        out = merged

    return out, {
        "game_changed": game_changed,
        "struct_changed": struct_changed,
        "singer_shift_st": round(singer_shift_st, 4),
    }


def merge_multi_res_predictions(preds: list[dict[str, Any]], weights: list[float] | None = None) -> dict[str, Any]:
    """Combine predictions (probabilities + span_reps) across V7.0 (long-window) and V7.1 (sharp-window) ensembles."""
    if len(preds) == 1:
        return preds[0]
    ws = weights or [1.0] * len(preds)
    w_sum = sum(ws) or 1.0
    st = sum((w / w_sum) * p["state_probs"].astype(np.float64) for p, w in zip(preds, ws))
    mc = sum((w / w_sum) * p["mc_probs"].astype(np.float64) for p, w in zip(preds, ws))
    pp = sum((w / w_sum) * p["pitch_probs"].astype(np.float64) for p, w in zip(preds, ws))
    span_reps: list[Any] = []
    for p in preds:
        span_reps.extend(p.get("span_reps") or [])
    return {
        "state_probs": st.astype(np.float32),
        "mc_probs": mc.astype(np.float32),
        "pitch_probs": pp.astype(np.float32),
        "span_reps": span_reps,
    }


def compute_hcqt_for_existing_slots(
    cqt_gpu: GpuCqt36,
    dk_wav_16k: np.ndarray,
    resid_wav_16k: np.ndarray | None,
    inst_wav_16k: np.ndarray | None,
    slot_starts_ms: np.ndarray,
    slot_ends_ms: np.ndarray,
    inst_tune_st: float,
) -> np.ndarray:
    """Compute a second-resolution HCQT tensor `[G, 12, 180]` aligned to existing beat-grid slots."""
    dk_h1, dk_h23 = cqt_gpu.compute_hcqt(dk_wav_16k, tune_st=inst_tune_st)
    if resid_wav_16k is not None and len(resid_wav_16k) >= CQT_SR // 2:
        res_h1, _ = cqt_gpu.compute_hcqt(resid_wav_16k, tune_st=inst_tune_st)
    else:
        res_h1 = np.zeros_like(dk_h1)
    has_inst = inst_wav_16k is not None and len(inst_wav_16k) >= CQT_SR // 2
    if has_inst and inst_wav_16k is not None:
        inst_h1, _ = cqt_gpu.compute_hcqt(inst_wav_16k, tune_st=inst_tune_st)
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

    s_sec = slot_starts_ms.astype(np.float64) / 1000.0
    e_sec = slot_ends_ms.astype(np.float64) / 1000.0
    G = len(s_sec)
    hcqt = np.zeros((G, 12, N_CQT_BINS), dtype=np.float32)
    for g in range(G):
        st, en = float(s_sec[g]), float(e_sec[g])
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


def transcribe_v7_from_separated(
    dk_path: Path,
    ha_path: Path | None,
    *,
    deux_voc_path: Path | None = None,
    inst_path: Path | None = None,
    inst_wav_16k: np.ndarray | None = None,
    bpm_changes: list[dict[str, Any]],
    hfa_words: list[dict[str, Any]] | None = None,
    is_triplet: bool | None = None,
    language: str = "ja",
    v7_ckpt: Path | None = None,
    v71_ckpt: Path | None = None,
    gse: GameSoftExtractor | None = None,
    hfa_aligner: HubertFAJapaneseAligner | None = None,
    cfg: V7DecodeConfig = V7DecodeConfig(),
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Full end-to-end V7/V7.1 BeatMoraFormer production transcription on separated stems."""
    gse = gse or GameSoftExtractor(device=device)
    cqt_sharp = GpuCqt36(device=device, sharp_multires=True)
    cqt_long = GpuCqt36(device=device, sharp_multires=False)

    dk_16, _ = librosa.load(str(dk_path), sr=CQT_SR, mono=True)
    resid_16 = None
    if deux_voc_path is not None and deux_voc_path.exists():
        dx_16, _ = librosa.load(str(deux_voc_path), sr=CQT_SR, mono=True)
        L = min(len(dk_16), len(dx_16))
        resid_16 = (dx_16[:L] - dk_16[:L]).astype(np.float32)
    inst_16 = inst_wav_16k.astype(np.float32) if inst_wav_16k is not None else None
    if inst_16 is None and inst_path is not None and inst_path.exists():
        inst_16, _ = librosa.load(str(inst_path), sr=CQT_SR, mono=True)
        inst_16 = inst_16.astype(np.float32)

    use_v71 = v71_ckpt is not None and v71_ckpt.exists()
    use_v70 = v7_ckpt is not None and v7_ckpt.exists()
    assert use_v71 or use_v70, "Need at least one BeatMoraFormer checkpoint (v7 or v71)!"

    # Extract canonical beat-grid tensors once (using sharp HCQT if v71 present, else long HCQT)
    primary_cqt = cqt_sharp if use_v71 else cqt_long
    tensors_primary = extract_beat_mora_song_tensors(
        gse=gse,
        cqt_gpu=primary_cqt,
        hfa_aligner=hfa_aligner,
        dk_path=dk_path,
        ha_path=ha_path,
        resid_wav_16k=resid_16,
        inst_wav_16k=inst_16,
        bpm_changes=bpm_changes,
        hfa_words=hfa_words or [],
        is_triplet=is_triplet,
    )

    sm_cfg = SemiMarkovConfig(
        mode="grid_viterbi",
        attack_bonus=cfg.attack_bonus,
        hold_insert_bias=cfg.hold_insert_bias,
        rest_bias=cfg.rest_bias,
        sustain_bias=cfg.sustain_bias,
        same_pitch_hold_pen=cfg.same_pitch_hold_pen,
        tta_shifts=cfg.tta_shifts,
        style_vec=cfg.style_vec,
    )

    preds: list[dict[str, Any]] = []
    weights: list[float] = []
    if use_v71 and v71_ckpt is not None:
        m71, _ = load_beat_mora_ensemble(v71_ckpt, device=device)
        preds.append(run_beat_mora_tta(m71, tensors_primary, device=device, cfg=sm_cfg))
        weights.append(cfg.w_v71 if use_v70 else 1.0)
    if use_v70 and v7_ckpt is not None:
        m70, _ = load_beat_mora_ensemble(v7_ckpt, device=device)
        if use_v71:
            t_v70 = dict(tensors_primary)
            t_v70["hcqt"] = compute_hcqt_for_existing_slots(
                cqt_long,
                dk_16.astype(np.float32),
                resid_16,
                inst_16,
                tensors_primary["slot_starts_ms"],
                tensors_primary["slot_ends_ms"],
                float(tensors_primary["inst_tune_st"]),
            )
        else:
            t_v70 = tensors_primary
        preds.append(run_beat_mora_tta(m70, t_v70, device=device, cfg=sm_cfg))
        weights.append((1.0 - cfg.w_v71) if use_v71 else 1.0)

    pred = merge_multi_res_predictions(preds, weights)
    if hfa_words:
        pred["state_probs"] = apply_off_lyric_gate(
            pred["state_probs"],
            tensors_primary["slot_starts_ms"],
            hfa_words,
            dist_sec=cfg.off_lyric_dist_sec,
            pen=cfg.off_lyric_pen,
        )

    notes = decode_beat_mora_semi_markov(pred, tensors_primary, hfa_words, cfg=sm_cfg, attach_span_probs=True)

    gp257 = None
    if cfg.game_span_weight > 0.0 and notes:
        wav_dk_44, _ = librosa.load(str(dk_path), sr=gse.sr, mono=True)
        ivs = [(float(n["audio_start_ms"]) / 1000.0, float(n["audio_end_ms"]) / 1000.0) for n in notes]
        gp257 = gse.estimate_intervals_probs(wav_dk_44, ivs)

    notes, post_stats = fuse_span_pitch_and_bayesian_structure(
        notes,
        bpm_changes,
        game_probs_257_by_sz=gp257,
        game_weight=cfg.game_span_weight,
        use_intonation_shift=cfg.use_intonation_shift,
        bayesian_beta=cfg.bayesian_struct_beta,
        bayesian_max_conf=cfg.bayesian_struct_max_conf,
        has_lyrics=bool(hfa_words),
    )
    info = {
        "sub_div": int(tensors_primary["sub_div"]),
        "is_triplet": int(tensors_primary["sub_div"]) == 3,
        "G": len(tensors_primary["slot_beats"]),
        "n_notes": len(notes),
        **post_stats,
    }
    return notes, info
