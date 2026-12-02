"""Train V7 BeatMoraFormer 3-seed ensemble strictly on `train_gold_v2` (700 tracks),
validating strictly on `val_orig10` (10 full-mix) + `val_gold` (14 bulk).

Strict test-split isolation: NEVER reads `test_orig4` or `test_gold`!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vocal_to_midi.beat_mora_features import N_PITCH
from vocal_to_midi.beat_mora_former import BeatMoraFormer, build_beat_lag_matrices
from vocal_to_midi.evaluate import evaluate_notes, load_gt_notes
from vocal_to_midi.semi_markov_decoder import SemiMarkovConfig, decode_beat_mora_semi_markov

ROOT = Path(__file__).resolve().parents[1]
SPLITS_V2 = ROOT / "configs/splits_gold_v2.json"
V7_FM_DIR = ROOT / "data/v7_tensors/fullmix"
V7_BK_DIR = ROOT / "data/v7_tensors/bulk"
CACHE_V6_FM = ROOT / "data/cache_v6_fullmix"
CACHE_V6_BK = ROOT / "data/cache_v6_bulk"
ORIG_PROC = ROOT / "data/processed"
BULK_PROC = ROOT / "data/processed_bulk"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _roll_np_zero(arr: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return arr
    out = np.zeros_like(arr)
    if shift > 0:
        out[..., shift:] = arr[..., :-shift]
    else:
        out[..., :shift] = arr[..., -shift:]
    return out


def _load_song_item(
    slug: str,
    npz_path: Path,
    cache_path: Path | None = None,
    gt_dir: Path | None = None,
    hcqt_override_path: Path | None = None,
) -> dict[str, Any]:
    d = dict(np.load(str(npz_path)))
    rmat, p_idx, p_sh = build_beat_lag_matrices(d["slot_beats"], d["repeat_lags"])
    nz_r, nz_c = np.nonzero(rmat)
    nz_v = rmat[nz_r, nz_c].astype(np.float16)
    hcqt_arr = np.load(str(hcqt_override_path)) if (hcqt_override_path is not None and hcqt_override_path.exists()) else d["hcqt"]
    item: dict[str, Any] = {
        "slug": slug,
        "G": int(len(d["slot_beats"])),
        "hcqt": hcqt_arr,                       # [G, 12, 180] float16
        "game_pitch": d["game_pitch"],          # [G, 3, 60] float16
        "slot_feats": d["slot_feats"],          # [G, 38] float16
        "mora_feats": d["mora_feats"],          # [M, 14] float32
        "slot_starts_ms": d["slot_starts_ms"],  # [G] float32
        "slot_ends_ms": d["slot_ends_ms"],      # [G] float32
        "slot_beats": d["slot_beats"],          # [G] float32
        "repeat_lags": d["repeat_lags"],        # [K, 4] int32
        "rmat_r": nz_r.astype(np.int32),
        "rmat_c": nz_c.astype(np.int32),
        "rmat_v": nz_v,
        "partner_idx": p_idx.astype(np.int32),
        "partner_shift": p_sh.astype(np.int16),
        "y_state": d["y_state"],                # [G] int8
        "y_pitch": d["y_pitch"],                # [G] int16
        "y_mora_cnt": d["y_mora_cnt"],          # [G] int8
        "y_spans": d["y_spans"],                # [N, 4] int32
        "style_vec": d.get("style_vec", np.array([0.035, 0.028, 0.35, 0.0], dtype=np.float32)),
    }
    if cache_path is not None and cache_path.exists():
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        item["hfa_words"] = c.get("hfa_words") or []
    if gt_dir is not None and gt_dir.exists():
        ref_i, ref_m, gt = load_gt_notes(gt_dir)
        item["ref_i"] = ref_i
        item["ref_m"] = ref_m
        item["title"] = str(gt.get("title") or slug)
    return item


def _augment_and_collate(
    items: list[dict[str, Any]],
    *,
    rng: np.random.Generator,
    max_g: int = 4400,
    train: bool = True,
) -> dict[str, Any]:
    """Apply rich pitch-equivariant + domain-bridging augmentations and collate a batch."""
    B = len(items)
    G_max = min(max_g, max(it["G"] for it in items))
    M_max = max(1, max(len(it["mora_feats"]) for it in items))

    hcqt_b = np.zeros((B, G_max, 12, 180), dtype=np.float32)
    gp_b = np.zeros((B, G_max, 3, N_PITCH), dtype=np.float32)
    sf_b = np.zeros((B, G_max, 38), dtype=np.float32)
    sb_b = np.zeros((B, G_max), dtype=np.float32)
    mf_b = np.zeros((B, M_max, 14), dtype=np.float32)
    mpad_b = np.ones((B, M_max), dtype=bool)
    pad_b = np.ones((B, G_max), dtype=bool)
    rmat_b = np.zeros((B, G_max, G_max), dtype=np.float32)
    pidx_b = np.full((B, G_max), -1, dtype=np.int64)
    psh_b = np.zeros((B, G_max), dtype=np.int64)
    style_b = np.zeros((B, 4), dtype=np.float32)

    ys_b = np.full((B, G_max), -100, dtype=np.int64)
    yp_b = np.full((B, G_max), -100, dtype=np.int64)
    ymc_b = np.full((B, G_max), -100, dtype=np.int64)
    spans_list: list[list[tuple[int, int, int]]] = []

    for bi, it in enumerate(items):
        G = min(it["G"], G_max)
        hc = it["hcqt"][:G].astype(np.float32).copy()
        gp = it["game_pitch"][:G].astype(np.float32).copy()
        sf = it["slot_feats"][:G].astype(np.float32).copy()
        sb = it["slot_beats"][:G].astype(np.float32).copy()
        mf = it["mora_feats"].astype(np.float32).copy()
        ys = it["y_state"][:G].astype(np.int64).copy()
        yp = it["y_pitch"][:G].astype(np.int64).copy()
        ymc = it["y_mora_cnt"][:G].astype(np.int64).copy()
        sv = it["style_vec"].astype(np.float32).copy()
        sp_raw = it["y_spans"]

        # Fast O(nnz) scatter of precomputed beat-lag repeat matrix
        drop_struct = train and (rng.random() < 0.20)
        if not drop_struct:
            rr, rc, rv = it["rmat_r"], it["rmat_c"], it["rmat_v"]
            if len(rr) > 0:
                if G < it["G"]:
                    m_in = (rr < G) & (rc < G)
                    rr, rc, rv = rr[m_in], rc[m_in], rv[m_in]
                rmat_b[bi, rr, rc] = rv.astype(np.float32)
            pidx_i = it["partner_idx"][:G]
            if G < it["G"]:
                pidx_i = np.where(pidx_i < G, pidx_i, -1)
            pidx_b[bi, :G] = pidx_i
            psh_b[bi, :G] = it["partner_shift"][:G]

        shift_st = 0
        if train:
            # 1. Exact Pitch-Equivariant Transposition Augmentation (+-6 semitones!)
            shift_st = int(rng.integers(-6, 7))
            if shift_st != 0:
                hc = _roll_np_zero(hc, 3 * shift_st)
                gp = _roll_np_zero(gp, shift_st)
                valid_p = yp >= 0
                yp_sh = yp + shift_st
                oob = valid_p & ((yp_sh < 0) | (yp_sh >= N_PITCH))
                yp = np.where(valid_p, yp_sh, -100)
                yp[oob] = -100

            # 2. Singer-vs-Band Micro-Detune Jitter (+-33 cents on vocal HCQT ONLY, target unchanged!)
            # Directly teaches invariance to flat/sharp singers (like 5168/5190/4849)!
            if rng.random() < 0.35:
                sub_sh = int(rng.choice([-1, 1]))
                hc[:, :10, :] = _roll_np_zero(hc[:, :10, :], sub_sh)

            # 3. Domain-Bridging Channel Dropout & Scale Jitter (GPU Gaussian noise added right after H2D!)
            # 3a. Instrumental channels [10..11]
            if rng.random() < 0.15:
                hc[:, 10:12, :] = 0.0
                sf[:, 37] = 0.0
            else:
                hc[:, 10:12, :] = np.clip(hc[:, 10:12, :] * float(rng.uniform(0.72, 1.28)), 0.0, 3.0)
            # 3b. Vocal residual channels [8..9]
            if rng.random() < 0.22:
                hc[:, 8:10, :] = 0.0
            else:
                hc[:, 8:10, :] = np.clip(hc[:, 8:10, :] * float(rng.uniform(0.60, 1.40)), 0.0, 3.0)
            # 3c. Lead vocal HCQT mild gain jitter
            hc[:, :8, :] = np.clip(hc[:, :8, :] * float(rng.uniform(0.85, 1.15)), 0.0, 3.0)
            # 3d. GAME pitch channel dropout/jitter (forces model to ALSO rely on 36-bpo HCQT!)
            r_gp = rng.random()
            if r_gp < 0.12:
                gp[:] = 1.0 / N_PITCH
            elif r_gp < 0.35:
                # Drop 1 random GAME scale (S, M, or L)
                gp[:, int(rng.integers(0, 3)), :] = 1.0 / N_PITCH
            # 3e. Bridge bulk `ref` soft boundaries <-> full-mix `ha` soft boundaries!
            if rng.random() < 0.28:
                for k_idx in (0, 2, 4, 6, 8, 10):
                    sf[:, k_idx + 1] = np.clip(
                        sf[:, k_idx] + rng.normal(0.0, 0.05, size=(G,)).astype(np.float32),
                        0.0,
                        1.0,
                    )
            sf[:, :12] = np.clip(sf[:, :12] * float(rng.uniform(0.85, 1.15)), 0.0, 1.0)
            # 3f. HubertFA timing jitter (+-0.28 slots) & 15% full mora dropout (lyrics-free robustness!)
            if len(mf) > 0:
                jit = rng.normal(0.0, 0.28, size=(len(mf), 1)).astype(np.float32)
                mf[:, 0:2] = np.clip(mf[:, 0:2] + jit, 0.0, float(G - 1))
            if rng.random() < 0.15:
                mf = np.zeros((0, 14), dtype=np.float32)
            # 3g. Style FiLM dropout (25% neutral style)
            if rng.random() < 0.25:
                sv = np.array([0.035, 0.028, 0.35, 0.0], dtype=np.float32)

        hcqt_b[bi, :G] = hc
        gp_b[bi, :G] = gp
        sf_b[bi, :G] = sf
        sb_b[bi, :G] = sb
        pad_b[bi, :G] = False
        ys_b[bi, :G] = ys
        yp_b[bi, :G] = yp
        ymc_b[bi, :G] = ymc
        style_b[bi] = sv

        M = len(mf)
        if M > 0:
            mf_b[bi, :M] = mf
            mpad_b[bi, :M] = False

        # Collect exact GT spans + jittered spans for exposure-bias-robust Span Pitch Head training!
        sp_song: list[tuple[int, int, int]] = []
        for row in sp_raw:
            g0, g1, p_cls = int(row[0]), int(row[1]), int(row[2]) + shift_st
            if g0 >= G or not (0 <= p_cls < N_PITCH):
                continue
            g1 = min(G, max(g0 + 1, g1))
            sp_song.append((g0, g1, p_cls))
            if train and rng.random() < 0.50:
                jg0 = max(0, min(G - 1, g0 + int(rng.choice([-1, 0, 1]))))
                jg1 = max(jg0 + 1, min(G, g1 + int(rng.choice([-1, 0, 1]))))
                if jg0 != g0 or jg1 != g1:
                    sp_song.append((jg0, jg1, p_cls))
        spans_list.append(sp_song)

    return {
        "hcqt": torch.from_numpy(hcqt_b),
        "game_pitch": torch.from_numpy(gp_b),
        "slot_feats": torch.from_numpy(sf_b),
        "slot_beats": torch.from_numpy(sb_b),
        "mora_feats": torch.from_numpy(mf_b),
        "mora_pad_mask": torch.from_numpy(mpad_b),
        "pad_mask": torch.from_numpy(pad_b),
        "repeat_mat": torch.from_numpy(rmat_b),
        "partner_idx": torch.from_numpy(pidx_b),
        "partner_shift": torch.from_numpy(psh_b),
        "style_vec": torch.from_numpy(style_b),
        "y_state": torch.from_numpy(ys_b),
        "y_pitch": torch.from_numpy(yp_b),
        "y_mora_cnt": torch.from_numpy(ymc_b),
        "spans": spans_list,
    }


@torch.inference_mode()
def evaluate_val_split(
    models: BeatMoraFormer | list[BeatMoraFormer],
    val_items: list[dict[str, Any]],
    *,
    device: str = "cuda",
    cfg: SemiMarkovConfig = SemiMarkovConfig(tta_shifts=(0,)),
) -> dict[str, float]:
    m_list = models if isinstance(models, list) else [models]
    for m in m_list:
        m.eval()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    on_l, p_l, off_l, ex5_l = [], [], [], []
    for it in val_items:
        G = it["G"]
        hc = torch.from_numpy(it["hcqt"].astype(np.float32)).unsqueeze(0).to(dev)
        gp = torch.from_numpy(it["game_pitch"].astype(np.float32)).unsqueeze(0).to(dev)
        sf = torch.from_numpy(it["slot_feats"].astype(np.float32)).unsqueeze(0).to(dev)
        sb = torch.from_numpy(it["slot_beats"].astype(np.float32)).unsqueeze(0).to(dev)
        mf = torch.from_numpy(it["mora_feats"].astype(np.float32)).unsqueeze(0).to(dev)
        mpad = torch.zeros((1, mf.shape[1]), dtype=torch.bool, device=dev)
        sv = torch.tensor(cfg.style_vec, dtype=torch.float32, device=dev).unsqueeze(0)

        rmat_np, pidx_np, psh_np = build_beat_lag_matrices(it["slot_beats"], it["repeat_lags"])
        rmat = torch.from_numpy(rmat_np).unsqueeze(0).to(dev)
        pidx = torch.from_numpy(pidx_np).unsqueeze(0).to(dev)
        psh = torch.from_numpy(psh_np).unsqueeze(0).to(dev)

        state_p = np.zeros((G, 4), dtype=np.float64)
        mc_p = np.zeros((G, 3), dtype=np.float64)
        pitch_p = np.zeros((G, N_PITCH), dtype=np.float64)
        span_reps = []
        n_ev = 0

        for sh in cfg.tta_shifts:
            hc_s = torch.zeros_like(hc)
            gp_s = torch.zeros_like(gp)
            if sh == 0:
                hc_s, gp_s = hc, gp
            elif sh > 0:
                hc_s[..., 3 * sh :] = hc[..., : -3 * sh]
                gp_s[..., sh:] = gp[..., :-sh]
            else:
                hc_s[..., : 3 * sh] = hc[..., -3 * sh :]
                gp_s[..., :sh] = gp[..., -sh:]

            for m in m_list:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = m(hc_s, gp_s, sf, sb, mf, mpad, sv, repeat_mat=rmat, partner_idx=pidx, partner_shift=psh)
                state_p += F.softmax(out["state_logits"][0].float(), dim=-1).cpu().numpy()
                mc_p += F.softmax(out["mora_cnt_logits"][0].float(), dim=-1).cpu().numpy()
                pp_s = F.softmax(out["pitch_logits"][0].float(), dim=-1)
                if sh == 0:
                    pp_u = pp_s
                elif sh > 0:
                    pp_u = torch.zeros_like(pp_s)
                    pp_u[..., :-sh] = pp_s[..., sh:]
                else:
                    pp_u = torch.zeros_like(pp_s)
                    pp_u[..., -sh:] = pp_s[..., :sh]
                pitch_p += pp_u.cpu().numpy()
                span_reps.append((m, sh, out["h"][0].float(), out["f_pitch"][0].float(), out["f_partner"][0].float(), out["pitch_logits"][0].float()))
                n_ev += 1

        pred = {
            "state_probs": (state_p / max(1, n_ev)).astype(np.float32),
            "mc_probs": (mc_p / max(1, n_ev)).astype(np.float32),
            "pitch_probs": (pitch_p / max(1, n_ev)).astype(np.float32),
            "span_reps": span_reps,
        }
        notes = decode_beat_mora_semi_markov(pred, it, it.get("hfa_words"), cfg=cfg)
        if not notes:
            on_l.append(0.0); p_l.append(0.0); off_l.append(0.0); ex5_l.append(0.0)
            continue
        ei = np.array([[n["audio_start_ms"] / 1000.0, n["audio_end_ms"] / 1000.0] for n in notes], dtype=np.float64)
        em = np.array([float(n["midi"]) for n in notes], dtype=np.float64)
        met = evaluate_notes(it["ref_i"], it["ref_m"], ei, em, slug=it["slug"], title=it.get("title", it["slug"]))
        on_l.append(met.con_50_f1)
        p_l.append(met.conp_50_f1)
        off_l.append(met.conpoff_50_f1)
        # Strict exact-50ms (onset+pitch+offset within 50ms) diagnostic
        ex_hits = 0
        for rs, re, rm in zip(it["ref_i"][:, 0], it["ref_i"][:, 1], it["ref_m"]):
            ok = np.any((np.abs(ei[:, 0] - rs) <= 0.05) & (np.abs(ei[:, 1] - re) <= 0.05) & (np.abs(em - rm) < 0.5))
            if ok:
                ex_hits += 1
        ex5_l.append(ex_hits / max(1, len(it["ref_m"])))

    return {
        "con50": float(np.mean(on_l)),
        "conp50": float(np.mean(p_l)),
        "conpoff50": float(np.mean(off_l)),
        "ex5": float(np.mean(ex5_l)),
    }


def train_single_seed(
    seed: int,
    train_items: list[dict[str, Any]],
    val_orig: list[dict[str, Any]],
    val_gold: list[dict[str, Any]],
    *,
    arch: dict[str, Any],
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    wd: float,
    val_every: int,
    device: str,
    state_weights: tuple[float, float, float, float] = (1.0, 2.2, 3.2, 1.0),
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    model = BeatMoraFormer(**arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))

    n_steps_per_ep = math.ceil(len(train_items) / (batch_size * grad_accum))
    tot_steps = max(1, epochs * n_steps_per_ep)
    warmup_steps = max(1, int(0.08 * tot_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, tot_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    w_state = torch.tensor(list(state_weights), dtype=torch.float32, device=dev)
    w_mc = torch.tensor([1.8, 1.0, 2.2], dtype=torch.float32, device=dev)

    best_score = -1.0
    best_sd: dict[str, torch.Tensor] = {}
    best_info: dict[str, Any] = {}
    val_cfg = SemiMarkovConfig(mode="grid_viterbi", tta_shifts=(0,))

    print(f"\n=== Seed {seed}: training {len(train_items)} songs x {epochs} epochs (bs={batch_size}x{grad_accum}, lr={lr}) ===", flush=True)
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        # Length-bucketed shuffling: pair similar-length songs to cut padding waste & VRAM spikes!
        noisy_idx = sorted(range(len(train_items)), key=lambda i: train_items[i]["G"] + float(rng.normal(0.0, 220.0)))
        batches = [noisy_idx[i : i + batch_size] for i in range(0, len(noisy_idx), batch_size)]
        rng.shuffle(batches)

        opt.zero_grad(set_to_none=True)
        ep_loss, ep_st, ep_sp, n_b = 0.0, 0.0, 0.0, 0

        for bi, idxs in enumerate(batches):
            b_items = [train_items[k] for k in idxs]
            batch = _augment_and_collate(b_items, rng=rng, train=True)

            hcqt = batch["hcqt"].to(dev, non_blocking=True)
            # Fast on-GPU Gaussian jitter on HCQT (0.1ms vs 110ms on CPU!)
            hcqt[:, :, :8, :] = (hcqt[:, :, :8, :] + 0.03 * torch.randn_like(hcqt[:, :, :8, :])).clamp_(0.0, 3.0)
            hcqt[:, :, 10:12, :] = (hcqt[:, :, 10:12, :] + 0.05 * torch.randn_like(hcqt[:, :, 10:12, :])).clamp_(0.0, 3.0)
            gp = batch["game_pitch"].to(dev, non_blocking=True)
            sf = batch["slot_feats"].to(dev, non_blocking=True)
            sb = batch["slot_beats"].to(dev, non_blocking=True)
            mf = batch["mora_feats"].to(dev, non_blocking=True)
            mpad = batch["mora_pad_mask"].to(dev, non_blocking=True)
            pad = batch["pad_mask"].to(dev, non_blocking=True)
            rmat = batch["repeat_mat"].to(dev, non_blocking=True)
            pidx = batch["partner_idx"].to(dev, non_blocking=True)
            psh = batch["partner_shift"].to(dev, non_blocking=True)
            sv = batch["style_vec"].to(dev, non_blocking=True)
            ys = batch["y_state"].to(dev, non_blocking=True)
            yp = batch["y_pitch"].to(dev, non_blocking=True)
            ymc = batch["y_mora_cnt"].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    hcqt, gp, sf, sb, mf, mpad, sv,
                    pad_mask=pad, repeat_mat=rmat, partner_idx=pidx, partner_shift=psh,
                )
                l_state = F.cross_entropy(
                    out["state_logits"].reshape(-1, 4).float(),
                    ys.reshape(-1),
                    weight=w_state,
                    ignore_index=-100,
                    label_smoothing=0.02,
                )
                if (ymc >= 0).any():
                    l_mc = F.cross_entropy(
                        out["mora_cnt_logits"].reshape(-1, 3).float(),
                        ymc.reshape(-1),
                        weight=w_mc,
                        ignore_index=-100,
                    )
                else:
                    l_mc = out["mora_cnt_logits"].sum() * 0.0

                if (yp >= 0).any():
                    l_slot_p = F.cross_entropy(
                        out["pitch_logits"].reshape(-1, N_PITCH).float(),
                        yp.reshape(-1),
                        ignore_index=-100,
                        label_smoothing=0.03,
                    )
                else:
                    l_slot_p = out["pitch_logits"].sum() * 0.0

                # Span Pitch Head loss over exact + jittered GT spans!
                span_losses = []
                for s_i, sp_list in enumerate(batch["spans"]):
                    if not sp_list:
                        continue
                    sp_idx = [(g0, g1) for g0, g1, _ in sp_list]
                    sp_tgt = torch.tensor([p for _, _, p in sp_list], dtype=torch.long, device=dev)
                    sp_log = model.score_spans(
                        out["h"][s_i], out["f_pitch"][s_i], out["f_partner"][s_i], out["pitch_logits"][s_i], sp_idx
                    )
                    span_losses.append(F.cross_entropy(sp_log.float(), sp_tgt, label_smoothing=0.03))
                l_span_p = torch.stack(span_losses).mean() if span_losses else (out["pitch_logits"].sum() * 0.0)

                loss = (1.2 * l_state + 0.3 * l_mc + 0.8 * l_slot_p + 1.5 * l_span_p) / float(grad_accum)

            loss.backward()
            if ((bi + 1) % grad_accum == 0) or (bi + 1 == len(batches)):
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            ep_loss += float(loss.item()) * grad_accum
            ep_st += float(l_state.item())
            ep_sp += float(l_span_p.item())
            n_b += 1

        dt = time.time() - t_ep
        do_val = (ep % val_every == 0) or (ep == epochs) or (ep == 1)
        if do_val:
            mo = evaluate_val_split(model, val_orig, device=device, cfg=val_cfg)
            mg = evaluate_val_split(model, val_gold, device=device, cfg=val_cfg)
            sel = 0.55 * (1.5 * mo["conp50"] + mo["conpoff50"]) + 0.45 * (1.5 * mg["conp50"] + mg["conpoff50"])
            star = ""
            if sel > best_score:
                best_score = sel
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_info = {"epoch": ep, "sel": sel, "val_orig10": mo, "val_gold14": mg}
                star = " *BEST*"
            print(
                f"  [S{seed} E{ep:02d}/{epochs}] {dt:4.1f}s lr={opt.param_groups[0]['lr']:.1e} "
                f"loss={ep_loss/n_b:.3f}(st={ep_st/n_b:.3f},sp={ep_sp/n_b:.3f}) | "
                f"orig10={mo['con50']:.4f}/{mo['conp50']:.4f}/{mo['conpoff50']:.4f}(Ex5={mo['ex5']*100:.1f}%) | "
                f"gold14={mg['con50']:.4f}/{mg['conp50']:.4f}/{mg['conpoff50']:.4f}(Ex5={mg['ex5']*100:.1f}%){star}",
                flush=True,
            )
        else:
            print(
                f"  [S{seed} E{ep:02d}/{epochs}] {dt:4.1f}s lr={opt.param_groups[0]['lr']:.1e} "
                f"loss={ep_loss/n_b:.3f}(st={ep_st/n_b:.3f},sp={ep_sp/n_b:.3f})",
                flush=True,
            )

    return best_sd, best_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=SPLITS_V2)
    parser.add_argument("--out", type=Path, default=ROOT / "models/beat_mora_former_v7.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=0.03)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--c-pitch", type=int, default=48)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.18)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--hcqt-override-dir", type=Path, default=None, help="Optional dir with sharp V7.1 HCQT .npy files")
    parser.add_argument("--use-global-key-context", action="store_true", help="Enable V7.1 pitch-equivariant global key & singer intonation context")
    parser.add_argument("--state-weights", type=float, nargs=4, default=[1.0, 2.2, 3.2, 1.0])
    args = parser.parse_args()

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    t0 = time.time()
    print(f"Loading V7 BeatMoraFormer tensors (hcqt_override={args.hcqt_override_dir}, key_ctx={args.use_global_key_context})...", flush=True)

    train_items = []
    for s in splits["train_gold_v2"]:
        p = V7_BK_DIR / f"{s}.npz"
        if p.exists():
            ov = (args.hcqt_override_dir / "bulk" / f"{s}.npy") if args.hcqt_override_dir else None
            train_items.append(_load_song_item(s, p, hcqt_override_path=ov))

    val_orig = []
    for s in splits["val_orig10"]:
        p = V7_FM_DIR / f"{s}.npz"
        if p.exists():
            ov = (args.hcqt_override_dir / "fullmix" / f"{s}.npy") if args.hcqt_override_dir else None
            val_orig.append(_load_song_item(s, p, CACHE_V6_FM / f"{s}.json", ORIG_PROC / s, hcqt_override_path=ov))

    val_gold = []
    for s in splits["val_gold"]:
        p = V7_BK_DIR / f"{s}.npz"
        if p.exists():
            ov = (args.hcqt_override_dir / "bulk" / f"{s}.npy") if args.hcqt_override_dir else None
            val_gold.append(_load_song_item(s, p, CACHE_V6_BK / f"{s}.json", BULK_PROC / s, hcqt_override_path=ov))

    print(
        f"Loaded train={len(train_items)}, val_orig10={len(val_orig)}, val_gold14={len(val_gold)} in {time.time()-t0:.1f}s!",
        flush=True,
    )
    assert len(train_items) >= 500, f"Too few train tensors ({len(train_items)}); wait for extraction!"
    assert len(val_orig) == 10 and len(val_gold) == 14

    arch = {
        "d_model": args.d_model,
        "c_pitch": args.c_pitch,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "dropout": args.dropout,
        "use_global_key_context": bool(args.use_global_key_context),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    state_dicts: list[dict[str, torch.Tensor]] = []
    seed_infos: list[dict[str, Any]] = []
    for seed in args.seeds:
        sd, info = train_single_seed(
            seed=seed,
            train_items=train_items,
            val_orig=val_orig,
            val_gold=val_gold,
            arch=arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            wd=args.wd,
            val_every=args.val_every,
            device=args.device,
            state_weights=tuple(args.state_weights),
        )
        state_dicts.append(sd)
        seed_infos.append({"seed": seed, **info})
        # Save incremental checkpoint after every seed!
        torch.save(
            {
                "version": "v7_beat_mora_former",
                "arch": arch,
                "seeds": args.seeds[: len(state_dicts)],
                "state_dicts": state_dicts,
                "seed_infos": seed_infos,
                "decode_cfg": {
                    "mode": "grid_viterbi",
                    "tta_shifts": [0, 3, -3, 6],
                    "style_vec": [0.035, 0.028, 0.35, 1.0],
                },
            },
            str(args.out),
        )
        print(f"Saved {len(state_dicts)}-seed checkpoint to {args.out}", flush=True)

    # Evaluate final full ensemble with 1-key AND 4-key TTA on val_orig10 + val_gold14!
    models = []
    for sd in state_dicts:
        m = BeatMoraFormer(**arch).to(args.device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    for label, shifts in (("Ensemble 1-key", (0,)), ("Ensemble 4-key TTA", (0, 3, -3, 6))):
        cfg = SemiMarkovConfig(mode="grid_viterbi", tta_shifts=shifts)
        mo = evaluate_val_split(models, val_orig, device=args.device, cfg=cfg)
        mg = evaluate_val_split(models, val_gold, device=args.device, cfg=cfg)
        print(
            f"\n>>> {label} ({len(models)} seeds): "
            f"val_orig10={mo['con50']:.4f}/{mo['conp50']:.4f}/{mo['conpoff50']:.4f}(Ex5={mo['ex5']*100:.1f}%) | "
            f"val_gold14={mg['con50']:.4f}/{mg['conp50']:.4f}/{mg['conpoff50']:.4f}(Ex5={mg['ex5']*100:.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
