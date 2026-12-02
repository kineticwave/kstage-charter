"""Locked V7.1 Multi-Resolution BeatMoraFormer Evaluation Suite.

Evaluates the locked 6-seed Multi-Resolution BeatMoraFormer (3x V7.1 sharp HCQT + Global Key/Intonation
+ 3x V7.0 long HCQT, 4-key TTA, Off-Lyric Gate, V6.5 Soft GAME Span Pitch, Bayesian Structural Consensus):
  - `--val-only`: evaluates ONLY `val_orig10` + `val_gold14`
  - `--held-out`: ONE-SHOT strictly held-out evaluation on `test_orig4` (GT & Auto-BPM) and `test_gold` (22 unseen).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import librosa
import mir_eval
import numpy as np
import torch

from vocal_to_midi.align_ja import HubertFAJapaneseAligner
from vocal_to_midi.beat_mora_former import load_beat_mora_ensemble
from vocal_to_midi.evaluate import evaluate_notes, load_gt_notes, midi_to_hz
from vocal_to_midi.game_soft import GameSoftExtractor
from vocal_to_midi.quantize import _get_seg_beat
from vocal_to_midi.semi_markov_decoder import SemiMarkovConfig, decode_beat_mora_semi_markov, run_beat_mora_tta
from vocal_to_midi.v7_pipeline import (
    V7DecodeConfig,
    apply_off_lyric_gate,
    fuse_span_pitch_and_bayesian_structure,
    merge_multi_res_predictions,
    transcribe_v7_from_separated,
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS_V2 = ROOT / "configs/splits_gold_v2.json"
V7_FM_DIR = ROOT / "data/v7_tensors/fullmix"
V7_BK_DIR = ROOT / "data/v7_tensors/bulk"
V71_FM_HCQT = ROOT / "data/v71_hcqt/fullmix"
V71_BK_HCQT = ROOT / "data/v71_hcqt/bulk"
CACHE_V6_FM = ROOT / "data/cache_v6_fullmix"
CACHE_V6_BK = ROOT / "data/cache_v6_bulk"
ORIG_PROC = ROOT / "data/processed"
BULK_PROC = ROOT / "data/processed_bulk"
ORIG_DK = ROOT / "data/separated/deux_karaoke"
ORIG_DEUX = ROOT / "data/separated/deux"
ORIG_HA = ROOT / "data/separated/hyperace_v2"
ORIG_AUDIO = ROOT / "data/raw/audio"
BULK_KAR = ROOT / "data/separated_bulk/karaoke"
BULK_RAW = ROOT / "data/raw/kstage_bulk"


def _find_kar(slug: str) -> Path:
    for ext in (".wav", ".flac"):
        p = BULK_KAR / f"{slug}{ext}"
        if p.exists() and p.stat().st_size > 10000:
            return p
    return BULK_RAW / f"{slug}.mp3"


def _count_offgrid(notes: list[dict[str, Any]], changes: list[dict[str, Any]], is_triplet: bool = False) -> int:
    sub = 3.0 if is_triplet else 4.0
    bad = 0
    for n in notes:
        b0, _, _, _ = _get_seg_beat(float(n["audio_start_ms"]), changes)
        b1, _, _, _ = _get_seg_beat(float(n["audio_end_ms"]), changes)
        if abs(b0 * sub - round(b0 * sub)) > 0.04 or abs(b1 * sub - round(b1 * sub)) > 0.04:
            bad += 1
    return bad


def _score_track(
    slug: str,
    title: str,
    notes: list[dict[str, Any]],
    ref_i: np.ndarray,
    ref_m: np.ndarray,
    hfa_words: list[dict[str, Any]],
    changes: list[dict[str, Any]],
    is_triplet: bool,
) -> dict[str, Any]:
    offg = _count_offgrid(notes, changes, is_triplet=is_triplet)
    ei = np.array([[n["audio_start_ms"] / 1000.0, n["audio_end_ms"] / 1000.0] for n in notes], dtype=np.float64)
    em = np.array([float(n["midi"]) for n in notes], dtype=np.float64)
    met = evaluate_notes(ref_i, ref_m, ei, em, slug=slug, title=title)
    m_on = mir_eval.transcription.match_notes(ref_i, midi_to_hz(ref_m), ei, midi_to_hz(em), onset_tolerance=0.05, pitch_tolerance=12000.0, offset_ratio=None)
    m_onp = mir_eval.transcription.match_notes(ref_i, midi_to_hz(ref_m), ei, midi_to_hz(em), onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=None)
    n_miss = len(ref_m) - len(m_on)
    n_ext = len(em) - len(m_on)
    n_bp = len(m_on) - len(m_onp)
    ex_hits = sum(
        1
        for rs, re, rm in zip(ref_i[:, 0], ref_i[:, 1], ref_m)
        if np.any((np.abs(ei[:, 0] - rs) <= 0.05) & (np.abs(ei[:, 1] - re) <= 0.05) & (np.abs(em - rm) < 0.5))
    )
    cov = sum(len(n.get("atoms_meta") or []) for n in notes) / max(1, len(hfa_words)) if hfa_words else 1.0
    return {
        "slug": slug,
        "con50": met.con_50_f1,
        "conp50": met.conp_50_f1,
        "conpoff50": met.conpoff_50_f1,
        "conp100": met.conp_100_f1,
        "ex5": ex_hits / max(1, len(ref_m)),
        "miss": n_miss / max(1, len(ref_m)),
        "extra": n_ext / max(1, len(ref_m)),
        "bp": n_bp / max(1, len(ref_m)),
        "n_miss": n_miss,
        "n_ext": n_ext,
        "n_bp": n_bp,
        "n_pred": len(notes),
        "n_gt": len(ref_m),
        "lyr": cov,
        "offgrid": offg,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "con50": float(np.mean([r["con50"] for r in rows])),
        "conp50": float(np.mean([r["conp50"] for r in rows])),
        "conpoff50": float(np.mean([r["conpoff50"] for r in rows])),
        "conp100": float(np.mean([r["conp100"] for r in rows])),
        "ex5": float(np.mean([r["ex5"] for r in rows])),
        "miss": float(np.mean([r["miss"] for r in rows])),
        "extra": float(np.mean([r["extra"] for r in rows])),
        "bp": float(np.mean([r["bp"] for r in rows])),
        "lyr": float(np.mean([r["lyr"] for r in rows])),
        "offgrid": int(sum(r["offgrid"] for r in rows)),
    }


def _fmt(tag: str, r: dict[str, Any]) -> str:
    return (
        f"{tag:34s} (n={r['n']:2d}): "
        f"{r['con50']:.4f} / {r['conp50']:.4f} / {r['conpoff50']:.4f} "
        f"| P100={r['conp100']:.4f} Ex5={r['ex5']*100:4.1f}% "
        f"| M={r['miss']*100:3.1f}% E={r['extra']*100:3.1f}% BP={r['bp']*100:3.1f}% "
        f"| OffG={r['offgrid']} Lyr={r['lyr']*100:.1f}%"
    )


def eval_cached_split(
    slugs: list[str],
    v7_dir: Path,
    v71_hcqt_dir: Path,
    cache_dir: Path,
    gt_root: Path,
    *,
    is_fm: bool,
    m70: list[Any],
    m71: list[Any],
    gse: GameSoftExtractor,
    cfg: V7DecodeConfig,
    device: str,
    per_song: bool = False,
) -> dict[str, Any]:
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
    rows = []
    for s in slugs:
        t70 = dict(np.load(str(v7_dir / f"{s}.npz")))
        t71 = dict(t70)
        t71["hcqt"] = np.load(str(v71_hcqt_dir / f"{s}.npy"))
        c = json.loads((cache_dir / f"{s}.json").read_text(encoding="utf-8"))
        hw = c.get("hfa_words") or []
        ref_i, ref_m, gt = load_gt_notes(gt_root / s)
        ch = (gt.get("tempo_map") or {}).get("bpmChanges") or [{"startMs": 0, "bpm": gt.get("bpm", 120)}]

        p70 = run_beat_mora_tta(m70, t70, device=device, cfg=sm_cfg)
        p71 = run_beat_mora_tta(m71, t71, device=device, cfg=sm_cfg)
        pr = merge_multi_res_predictions([p71, p70], [cfg.w_v71, 1.0 - cfg.w_v71])
        if hw:
            pr["state_probs"] = apply_off_lyric_gate(
                pr["state_probs"], t71["slot_starts_ms"], hw, dist_sec=cfg.off_lyric_dist_sec, pen=cfg.off_lyric_pen
            )
        notes = decode_beat_mora_semi_markov(pr, t71, hw, cfg=sm_cfg, attach_span_probs=True)

        gp257 = None
        if cfg.game_span_weight > 0.0 and notes:
            wp = (ORIG_DK / f"{s}.wav") if is_fm else _find_kar(s)
            wav, _ = librosa.load(str(wp), sr=gse.sr, mono=True)
            gp257 = gse.estimate_intervals_probs(wav, [(n["audio_start_ms"] / 1000.0, n["audio_end_ms"] / 1000.0) for n in notes])

        notes, _ = fuse_span_pitch_and_bayesian_structure(
            notes,
            ch,
            game_probs_257_by_sz=gp257,
            game_weight=cfg.game_span_weight,
            use_intonation_shift=cfg.use_intonation_shift,
            bayesian_beta=cfg.bayesian_struct_beta,
            bayesian_max_conf=cfg.bayesian_struct_max_conf,
            has_lyrics=bool(hw),
        )
        r = _score_track(s, str(gt.get("title") or s), notes, ref_i, ref_m, hw, ch, int(t71["sub_div"]) == 3)
        rows.append(r)
        if per_song:
            print(
                f"  {s:6s}: {r['con50']:.4f} / {r['conp50']:.4f} / {r['conpoff50']:.4f} "
                f"| Ex5={r['ex5']*100:4.1f}% M={r['n_miss']:2d} E={r['n_ext']:2d} BP={r['n_bp']:2d} "
                f"| N={r['n_pred']:3d}/{r['n_gt']:3d} OffG={r['offgrid']} Lyr={r['lyr']*100:.0f}%",
                flush=True,
            )
    return _agg(rows)


def eval_auto_bpm_fullmix(
    slugs: list[str],
    *,
    v70_ckpt: Path,
    v71_ckpt: Path,
    gse: GameSoftExtractor,
    hfa_aligner: HubertFAJapaneseAligner,
    cfg: V7DecodeConfig,
    device: str,
) -> dict[str, Any]:
    """End-to-end production Auto-BPM evaluation on full-mix tracks (zero GT tempo/grid peeking!)."""
    rows = []
    for s in slugs:
        c = json.loads((CACHE_V6_FM / f"{s}.json").read_text(encoding="utf-8"))
        hw = c.get("hfa_words") or []
        ref_i, ref_m, gt = load_gt_notes(ORIG_PROC / s)
        gt_ch = (gt.get("tempo_map") or {}).get("bpmChanges") or [{"startMs": 0, "bpm": gt.get("bpm", 120)}]
        auto_ch = c.get("auto_bpm_changes") or gt_ch

        mix_16, _ = librosa.load(str(ORIG_AUDIO / f"{s}.mp3"), sr=16000, mono=True)
        dx_16, _ = librosa.load(str(ORIG_DEUX / f"{s}.flac"), sr=16000, mono=True)
        L = min(len(mix_16), len(dx_16))
        inst_16 = (mix_16[:L] - dx_16[:L]).astype(np.float32)

        notes, info = transcribe_v7_from_separated(
            ORIG_DK / f"{s}.wav",
            ORIG_HA / f"{s}.flac",
            deux_voc_path=ORIG_DEUX / f"{s}.flac",
            inst_wav_16k=inst_16,
            bpm_changes=auto_ch,
            hfa_words=hw,
            is_triplet=None,
            v7_ckpt=v70_ckpt,
            v71_ckpt=v71_ckpt,
            gse=gse,
            hfa_aligner=hfa_aligner,
            cfg=cfg,
            device=device,
        )
        r = _score_track(s, str(gt.get("title") or s), notes, ref_i, ref_m, hw, auto_ch, bool(info["is_triplet"]))
        rows.append(r)
        print(
            f"  [AutoBPM] {s:6s}: {r['con50']:.4f} / {r['conp50']:.4f} / {r['conpoff50']:.4f} "
            f"| Ex5={r['ex5']*100:4.1f}% M={r['n_miss']:2d} E={r['n_ext']:2d} BP={r['n_bp']:2d} "
            f"| N={r['n_pred']:3d}/{r['n_gt']:3d} OffG={r['offgrid']} Lyr={r['lyr']*100:.0f}%",
            flush=True,
        )
    return _agg(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v70-ckpt", type=Path, default=ROOT / "models/beat_mora_former_v7.pt")
    parser.add_argument("--v71-ckpt", type=Path, default=ROOT / "models/beat_mora_former_v71.pt")
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--per-song", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if not args.val_only and not args.held_out:
        args.val_only = True

    splits = json.loads(SPLITS_V2.read_text(encoding="utf-8"))
    cfg = V7DecodeConfig()
    m70, _ = load_beat_mora_ensemble(args.v70_ckpt, device=args.device)
    m71, _ = load_beat_mora_ensemble(args.v71_ckpt, device=args.device)
    gse = GameSoftExtractor(device=args.device)
    print(f"Loaded LOCKED V7.1 Multi-Res Ensemble (3x V7.1 + 3x V7.0) | cfg={cfg}", flush=True)

    if args.val_only:
        print("\n=== LOCKED V7.1 MULTI-RES EVALUATION: VALIDATION SPLITS ===", flush=True)
        ro = eval_cached_split(splits["val_orig10"], V7_FM_DIR, V71_FM_HCQT, CACHE_V6_FM, ORIG_PROC, is_fm=True, m70=m70, m71=m71, gse=gse, cfg=cfg, device=args.device, per_song=args.per_song)
        print(_fmt("val_orig10 (full-mix GT BPM)", ro), flush=True)
        rg = eval_cached_split(splits["val_gold"], V7_BK_DIR, V71_BK_HCQT, CACHE_V6_BK, BULK_PROC, is_fm=False, m70=m70, m71=m71, gse=gse, cfg=cfg, device=args.device, per_song=args.per_song)
        print(_fmt("val_gold14 (bulk GT BPM)", rg), flush=True)

    if args.held_out:
        print("\n=== ONE-SHOT STRICTLY HELD-OUT FINAL EVALUATION (LOCKED V7.1 MULTI-RES) ===", flush=True)
        rt4_gt = eval_cached_split(splits["test_orig4"], V7_FM_DIR, V71_FM_HCQT, CACHE_V6_FM, ORIG_PROC, is_fm=True, m70=m70, m71=m71, gse=gse, cfg=cfg, device=args.device, per_song=True)
        print(_fmt("test_orig4 (full-mix GT BPM)", rt4_gt), flush=True)

        hfa = HubertFAJapaneseAligner()
        rt4_auto = eval_auto_bpm_fullmix(splits["test_orig4"], v70_ckpt=args.v70_ckpt, v71_ckpt=args.v71_ckpt, gse=gse, hfa_aligner=hfa, cfg=cfg, device=args.device)
        print(_fmt("test_orig4 (full-mix Auto-BPM)", rt4_auto), flush=True)

        rtg = eval_cached_split(splits["test_gold"], V7_BK_DIR, V71_BK_HCQT, CACHE_V6_BK, BULK_PROC, is_fm=False, m70=m70, m71=m71, gse=gse, cfg=cfg, device=args.device, per_song=True)
        print(_fmt("test_gold (22 unseen)", rtg), flush=True)


if __name__ == "__main__":
    main()
