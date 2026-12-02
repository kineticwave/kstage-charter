"""V7 BeatMoraFormer: Beat-Synchronized Multimodal Grid-Mora Transducer.

Full-song discrete beat-grid Transformer operating directly on canonical rhythmic slots g = 1..G:
  1. Pitch-Equivariant 2D ConvNeXt Stem over 3-stem 36-bpo HCQT [G, 12, 180] + V6 GAME [G, 3, 60]
     (100% pitch-translation equivariant -> exact +-6st transposition augmentation during training & 4-key TTA!).
  2. Style FiLM conditioning (`[hold_rate, diph_merge_rate, rest_frac, is_impurepug]`).
  3. Monotonic Mora-to-Slot Cross-Attention biased by HubertFA vowel spans.
  4. Full-Song Beat-Grid Transformer (Dual Index+Beat RoPE) + Exact Beat-Lag Structural Cross-Attention
     & Beat-Lag Pitch Evidence Transfer (Chorus 1 directly rescues Chorus 2's boundaries AND pitch!).
  5. Multi-Task Heads:
       - `state_logits`    [B, G, 4]  : {REST, ATTACK_ONSET, HOLD_ONSET, SUSTAIN}
       - `mora_cnt_logits` [B, G, 3]  : {0=hold, 1=single_mora, 2=merged_2+_mora}
       - `pitch_logits`    [B, G, 60] : pitch-equivariant per-slot MIDI (36..95)
       - `score_spans()`   [N, 60]    : span-level [early 30%, core 50%, tail 20%] pitch refiner!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vocal_to_midi.beat_mora_features import MIDI_MIN, N_CQT_BINS, N_PITCH

SLOT_FEAT_DIM = 38
MORA_FEAT_DIM = 14
STYLE_DIM = 4


def build_beat_lag_matrices(
    slot_beats: np.ndarray,
    repeat_lags: np.ndarray,
    *,
    bar_beats: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert compact `repeat_lags [K, 4] = (bar_a, bar_b, st_shift, sim_x1000)` into:
      - `repeat_mat` [G, G] float32: symmetric beat-lag attention mask
      - `partner_idx` [G] int64: best beat-lag partner slot for each slot g (-1 if none)
      - `partner_shift` [G] int64: semitone shift to map partner's pitch into g's key
    """
    G = len(slot_beats)
    repeat_mat = np.zeros((G, G), dtype=np.float32)
    partner_idx = np.full(G, -1, dtype=np.int64)
    partner_shift = np.zeros(G, dtype=np.int64)
    partner_best_sim = np.zeros(G, dtype=np.float32)
    if G == 0 or len(repeat_lags) == 0:
        return repeat_mat, partner_idx, partner_shift

    b0 = float(slot_beats[0])
    # Quantize beat positions to 1/12-beat keys for exact 1-to-1 slot matching (works for both 1/4 and 1/3!)
    rel_b = slot_beats - b0
    bar_ids = np.floor((rel_b + 1e-4) / bar_beats).astype(np.int32)
    in_bar_key = np.round((rel_b - bar_ids * bar_beats) * 12.0).astype(np.int32)
    lookup: dict[tuple[int, int], int] = {}
    for g in range(G):
        lookup[(int(bar_ids[g]), int(in_bar_key[g]))] = g

    for bar_a, bar_b, st_sh, sim_i in repeat_lags:
        sim = float(sim_i) / 1000.0
        for db in (0, 1):  # 2-bar window
            ba, bb = int(bar_a) + db, int(bar_b) + db
            for k12 in range(48):  # 4 beats * 12
                ga = lookup.get((ba, k12))
                gb = lookup.get((bb, k12))
                if ga is not None and gb is not None and ga != gb:
                    if sim > repeat_mat[ga, gb]:
                        repeat_mat[ga, gb] = sim
                        repeat_mat[gb, ga] = sim
                    # Map partner pitch into target slot's key:
                    # repeat_lags computed sim(w_flat[a], roll(w_vecs[b], +sh)) => pitch_a ~ pitch_b + sh
                    if sim > partner_best_sim[ga]:
                        partner_best_sim[ga] = sim
                        partner_idx[ga] = gb
                        partner_shift[ga] = int(st_sh)
                    if sim > partner_best_sim[gb]:
                        partner_best_sim[gb] = sim
                        partner_idx[gb] = ga
                        partner_shift[gb] = -int(st_sh)

    return repeat_mat, partner_idx, partner_shift


class Conv2dResBlock(nn.Module):
    """Pitch-time translation-equivariant depthwise-separable ConvNeXt-style 2D block."""

    def __init__(self, channels: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=(5, 5), padding=(2, 2), groups=channels)
        self.norm = nn.GroupNorm(8, channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.pw2 = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.drop(self.pw2(h))
        return x + h


class PitchEquivariantStem(nn.Module):
    """Maps 3-stem 36-bpo HCQT [B, G, 12, 180] + V6 GAME [B, G, 3, 60] -> F_pitch [B, G, 60, C_p]."""

    def __init__(self, c_pitch: int = 48, dropout: float = 0.10) -> None:
        super().__init__()
        self.c_pitch = c_pitch
        # Stride-3 along pitch collapses 3 sub-bins (33c) -> 1 semitone while capturing micro-intonation!
        self.cqt_down = nn.Sequential(
            nn.Conv2d(12, c_pitch, kernel_size=(3, 5), stride=(1, 3), padding=(1, 2)),
            nn.GroupNorm(8, c_pitch),
            nn.GELU(),
        )
        # Fuse cqt (c_pitch) + game_pitch (3) + harmonic shifts (+12, -12, +7, -7 of mean game_pitch = 4)
        self.fuse = nn.Sequential(
            nn.Conv2d(c_pitch + 7, c_pitch, kernel_size=1),
            nn.GroupNorm(8, c_pitch),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            Conv2dResBlock(c_pitch, dropout=dropout),
            Conv2dResBlock(c_pitch, dropout=dropout),
            Conv2dResBlock(c_pitch, dropout=dropout),
        )
        self.pool_attn = nn.Linear(c_pitch, 1)

    @staticmethod
    def _shift_pitch(x: torch.Tensor, shift: int) -> torch.Tensor:
        # Zero-padded pitch shift along last dim (prevents wrap-around artifact between C2 and B6!)
        out = torch.zeros_like(x)
        if shift > 0:
            out[..., shift:] = x[..., :-shift]
        elif shift < 0:
            out[..., :shift] = x[..., -shift:]
        else:
            out.copy_(x)
        return out

    def forward(
        self,
        hcqt: torch.Tensor,
        game_pitch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # hcqt: [B, G, 12, 180], game_pitch: [B, G, 3, 60]
        x_cqt = hcqt.permute(0, 2, 1, 3)            # [B, 12, G, 180]
        x_gp = game_pitch.permute(0, 2, 1, 3)       # [B, 3, G, 60]
        gp_m = x_gp.mean(dim=1, keepdim=True)       # [B, 1, G, 60]
        gp_harm = torch.cat([
            x_gp,
            self._shift_pitch(gp_m, 12),
            self._shift_pitch(gp_m, -12),
            self._shift_pitch(gp_m, 7),
            self._shift_pitch(gp_m, -7),
        ], dim=1)                                   # [B, 7, G, 60]

        h = self.cqt_down(x_cqt)                    # [B, C_p, G, 60]
        h = self.fuse(torch.cat([h, gp_harm], dim=1))
        h = self.blocks(h)                          # [B, C_p, G, 60]
        f_pitch = h.permute(0, 2, 3, 1).contiguous()  # [B, G, 60, C_p]

        # Summarize across 60 pitch bins -> [B, G, 2 * C_p]
        w = F.softmax(self.pool_attn(f_pitch), dim=2)  # [B, G, 60, 1]
        p_attn = (f_pitch * w).sum(dim=2)
        p_max = f_pitch.amax(dim=2)
        f_slot = torch.cat([p_attn, p_max], dim=-1)
        return f_pitch, f_slot


class MoraCrossAttentionBlock(nn.Module):
    """Monotonic cross-attention from beat slots G -> linguistic moras M biased by HubertFA spans."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        # Learned per-head Gaussian alignment sharpness (initialized ~1.2..2.5)
        self.raw_alpha = nn.Parameter(torch.linspace(0.4, 1.5, n_heads))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        m_emb: torch.Tensor,
        mora_dist: torch.Tensor,
        mora_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        # h: [B, G, D], m_emb: [B, M, D], mora_dist: [B, G, M], mora_pad_mask: [B, M] (True=pad)
        B, G, D = h.shape
        M = m_emb.shape[1]
        if M == 0:
            return h
        # Skip cross-attention cleanly for batch items with zero valid moras
        has_any_mora = (~mora_pad_mask).any(dim=1)  # [B]
        if not bool(has_any_mora.any()):
            return h

        q = self.q_proj(self.norm_q(h)).view(B, G, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(m_emb)).view(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        alpha = F.softplus(self.raw_alpha).view(1, self.n_heads, 1, 1)
        attn_bias = (-alpha * mora_dist.unsqueeze(1)).to(dtype=q.dtype)  # [B, H, G, M]
        # Mask padded moras (but keep index 0 finite for all-pad rows, then zero out residual below!)
        safe_pad = mora_pad_mask.clone()
        safe_pad[~has_any_mora, 0] = False
        attn_bias = attn_bias.masked_fill(safe_pad.view(B, 1, 1, M), float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=self.drop.p if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, G, D)
        out = self.drop(self.out_proj(out)) * has_any_mora.view(B, 1, 1).to(dtype=h.dtype)
        h = h + out
        h = h + self.ffn(self.norm2(h))
        return h


class BeatRoPESelfAttention(nn.Module):
    """Multi-head self-attention with dual Slot-Index + Musical-Beat RoPE and Beat-Lag Repeat Bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.repeat_bias = nn.Parameter(torch.full((n_heads,), 2.0, dtype=torch.float32))

        half = self.head_dim // 4
        inv_idx = 1.0 / (2048.0 ** (torch.arange(0, half, dtype=torch.float32) / max(1, half)))
        inv_beat = 1.0 / (512.0 ** (torch.arange(0, half, dtype=torch.float32) / max(1, half)))
        self.register_buffer("inv_idx", inv_idx, persistent=False)
        self.register_buffer("inv_beat", inv_beat, persistent=False)

    @staticmethod
    def _rot(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        c = torch.cos(freqs).to(dtype=x.dtype)
        s = torch.sin(freqs).to(dtype=x.dtype)
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        slot_beats: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        repeat_mat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, G, C = x.shape
        qkv = self.qkv(x).view(B, G, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Compute RoPE frequencies in float32 to avoid bf16 phase quantization at high beat/slot indices!
        pos = torch.arange(G, device=x.device, dtype=torch.float32).view(1, 1, G, 1)
        f_idx = pos * self.inv_idx.view(1, 1, 1, -1)
        f_beat = slot_beats.view(B, 1, G, 1).float() * self.inv_beat.view(1, 1, 1, -1)

        hd2 = self.head_dim // 2
        q = torch.cat([self._rot(q[..., :hd2], f_idx), self._rot(q[..., hd2:], f_beat)], dim=-1)
        k = torch.cat([self._rot(k[..., :hd2], f_idx), self._rot(k[..., hd2:], f_beat)], dim=-1)

        attn_mask = None
        if repeat_mat is not None:
            attn_mask = repeat_mat.unsqueeze(1).to(dtype=q.dtype) * self.repeat_bias.view(1, self.n_heads, 1, 1).to(dtype=q.dtype)
            if pad_mask is not None:
                attn_mask = attn_mask.masked_fill(pad_mask.view(B, 1, 1, G), float("-inf"))
        elif pad_mask is not None:
            attn_mask = ~pad_mask.view(B, 1, 1, G)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).contiguous().view(B, G, C))


class BeatTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = BeatRoPESelfAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        slot_beats: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        repeat_mat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), slot_beats, pad_mask, repeat_mat))
        x = x + self.ffn(self.norm2(x))
        return x


class BeatMoraFormer(nn.Module):
    """Full-Song Beat-Synchronized Multimodal Grid-Mora Transducer (V7)."""

    def __init__(
        self,
        d_model: int = 256,
        c_pitch: int = 48,
        n_layers: int = 6,
        n_heads: int = 8,
        dropout: float = 0.18,
        use_global_key_context: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.c_pitch = c_pitch
        self.use_global_key_context = use_global_key_context

        self.stem = PitchEquivariantStem(c_pitch=c_pitch, dropout=dropout * 0.5)
        self.slot_proj = nn.Sequential(
            nn.Linear(2 * c_pitch + SLOT_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.style_film = nn.Sequential(
            nn.Linear(STYLE_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

        # Mora sequence encoder + 2-layer monotonic cross-attention
        self.mora_in = nn.Sequential(nn.Linear(MORA_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.mora_gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.mora_xattn = nn.ModuleList([
            MoraCrossAttentionBlock(d_model, n_heads, dropout=dropout),
            MoraCrossAttentionBlock(d_model, n_heads, dropout=dropout),
        ])

        # Full-song Beat-Grid Transformer with Beat-Lag Repeat Attention Bias
        self.blocks = nn.ModuleList([BeatTransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)

        # Multi-task heads
        self.state_head = nn.Linear(d_model, 4)     # {REST, ATTACK, HOLD, SUSTAIN}
        self.mora_cnt_head = nn.Linear(d_model, 3)  # {0=hold, 1=1-mora, 2=2+-mora}

        # Pitch-equivariant slot pitch head (combines own F_pitch + beat-lag partner F_pitch + h FiLM + GAME residual)
        self.pitch_film = nn.Linear(d_model, 4 * c_pitch)
        self.pitch_scorer = nn.Sequential(
            nn.Linear(2 * c_pitch, c_pitch),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(c_pitch, 1),
        )
        self.game_log_weight = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))

        # Span-level [early 30%, core 50%, tail 20%] Pitch Refiner Head!
        self.span_film = nn.Linear(d_model + 2, 6 * c_pitch)  # modulates [early, core, tail] of F_pitch (3*c_pitch)
        self.span_scorer = nn.Sequential(
            nn.Linear(4 * c_pitch, c_pitch * 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(c_pitch * 2, 1),
        )
        self.span_slot_weight = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

        if use_global_key_context:
            # 100% Pitch-Equivariant Global Key/Scale [4 -> C_p] + Transposition-Invariant Singer Intonation [4 -> D]
            self.key_ctx_proj = nn.Sequential(
                nn.Linear(4, c_pitch),
                nn.GELU(),
                nn.Linear(c_pitch, c_pitch),
            )
            self.into_ctx_proj = nn.Sequential(
                nn.Linear(4, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_model),
            )

    @staticmethod
    def _compute_global_key_and_intonation(
        hcqt: torch.Tensor,
        game_pitch: torch.Tensor,
        pad_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 100% pitch-equivariant 12-PC key/harmony context [B, G, 60, 4]
        and transposition-invariant song-wide singer sub-bin intonation vector [B, 4].
        """
        B, G, _, _ = hcqt.shape
        valid = (~pad_mask).float().unsqueeze(-1) if pad_mask is not None else torch.ones((B, G, 1), device=hcqt.device, dtype=torch.float32)
        gp_m = game_pitch.float().mean(dim=2)  # [B, G, 60]
        # 1) Song-wide 12-PC vocal key profile (tiled to 60 bins)
        voc_sum = (gp_m * valid).sum(dim=1)  # [B, 60]
        voc_pc = voc_sum.view(B, 5, 12).sum(dim=1)  # [B, 12]
        voc_pc = voc_pc / (voc_pc.sum(dim=-1, keepdim=True) + 1e-5)
        song_voc_60 = voc_pc.repeat(1, 5).unsqueeze(1).expand(B, G, 60)

        # 2) Song-wide 12-PC instrumental key profile (from slot-body inst ch 10)
        inst_slot = hcqt[:, :, 10, :].float().view(B, G, 60, 3).mean(dim=-1)  # [B, G, 60]
        inst_sum = (inst_slot * valid).sum(dim=1)  # [B, 60]
        inst_pc = inst_sum.view(B, 5, 12).sum(dim=1)  # [B, 12]
        inst_pc = inst_pc / (inst_pc.sum(dim=-1, keepdim=True) + 1e-5)
        song_inst_60 = inst_pc.repeat(1, 5).unsqueeze(1).expand(B, G, 60)

        # 3) Local +-4s instrumental harmony 12-PC profile (from ch 11)
        inst_loc = hcqt[:, :, 11, :].float().view(B, G, 60, 3).mean(dim=-1)  # [B, G, 60]
        loc_pc = inst_loc.view(B, G, 5, 12).sum(dim=2)  # [B, G, 12]
        loc_pc = loc_pc / (loc_pc.sum(dim=-1, keepdim=True) + 1e-5)
        loc_inst_60 = loc_pc.repeat(1, 1, 5)

        # 4) Local octave-folded vocal chroma
        vloc_pc = gp_m.view(B, G, 5, 12).sum(dim=2)
        vloc_pc = vloc_pc / (vloc_pc.sum(dim=-1, keepdim=True) + 1e-5)
        loc_voc_60 = vloc_pc.repeat(1, 1, 5)

        key_ctx = torch.stack([song_voc_60, song_inst_60, loc_inst_60, loc_voc_60], dim=-1).to(dtype=hcqt.dtype)

        # Song-wide singer sub-bin intonation profile on settled vocal core (ch 2: [B, G, 60, 3])
        # Sub-bins (0=-33c, 1=0c, 2=+33c) weighted by active vocal pitch probability!
        h1_core = hcqt[:, :, 2, :].float().view(B, G, 60, 3)  # [B, G, 60, 3]
        w_act = (gp_m * valid).unsqueeze(-1)  # [B, G, 60, 1]
        sub_e = (h1_core * w_act).sum(dim=(1, 2)) / (w_act.sum(dim=(1, 2)) + 1e-4)  # [B, 3]
        sub_tot = sub_e.sum(dim=-1, keepdim=True) + 1e-4
        sub_norm = sub_e / sub_tot  # [B, 3]
        skew = (sub_e[:, 2:3] - sub_e[:, 0:1]) / sub_tot  # [B, 1]
        into_vec = torch.cat([sub_norm, skew * 4.0], dim=-1).to(dtype=hcqt.dtype)  # [B, 4]
        return key_ctx, into_vec

    @staticmethod
    def _gather_partner_pitch(
        f_pitch: torch.Tensor,
        partner_idx: torch.Tensor | None,
        partner_shift: torch.Tensor | None,
    ) -> torch.Tensor:
        """Gather beat-lag partner F_pitch [B, G, 60, C_p] shifted into slot g's musical key!"""
        B, G, P, C = f_pitch.shape
        if partner_idx is None or partner_shift is None:
            return torch.zeros_like(f_pitch)
        has_p = partner_idx >= 0  # [B, G]
        if not bool(has_p.any()):
            return torch.zeros_like(f_pitch)
        safe_idx = partner_idx.clamp(min=0, max=G - 1)
        idx_exp = safe_idx.view(B, G, 1, 1).expand(B, G, P, C)
        gathered = torch.gather(f_pitch, dim=1, index=idx_exp)  # [B, G, P, C]

        # Shift along pitch dim P per (b, g) by partner_shift[b, g]
        p_grid = torch.arange(P, device=f_pitch.device).view(1, 1, P) - partner_shift.unsqueeze(-1)  # [B, G, P]
        valid_p = (p_grid >= 0) & (p_grid < P) & has_p.unsqueeze(-1)
        p_safe = p_grid.clamp(0, P - 1).unsqueeze(-1).expand(B, G, P, C)
        shifted = torch.gather(gathered, dim=2, index=p_safe)
        return shifted * valid_p.unsqueeze(-1).to(dtype=f_pitch.dtype)

    def forward(
        self,
        hcqt: torch.Tensor,
        game_pitch: torch.Tensor,
        slot_feats: torch.Tensor,
        slot_beats: torch.Tensor,
        mora_feats: torch.Tensor,
        mora_pad_mask: torch.Tensor,
        style_vec: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        repeat_mat: torch.Tensor | None = None,
        partner_idx: torch.Tensor | None = None,
        partner_shift: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, G, _, _ = hcqt.shape
        f_pitch, f_slot_ac = self.stem(hcqt, game_pitch)  # [B, G, 60, C_p], [B, G, 2*C_p]

        h = self.slot_proj(torch.cat([f_slot_ac, slot_feats], dim=-1))
        # Style FiLM modulation
        sg, sb = self.style_film(style_vec).chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(sg).unsqueeze(1)) + 0.25 * sb.unsqueeze(1)

        # Monotonic Mora-to-Slot Cross-Attention
        M = mora_feats.shape[1]
        if M > 0:
            # Normalize raw slot coordinates [0, 1] -> [0, 1] and dur [2] -> O(1) before linear projection!
            m_in = mora_feats.clone()
            m_in[:, :, 0] = m_in[:, :, 0] / max(1.0, float(G))
            m_in[:, :, 1] = m_in[:, :, 1] / max(1.0, float(G))
            m_in[:, :, 2] = m_in[:, :, 2] / 4.0
            m_in = m_in.masked_fill(mora_pad_mask.unsqueeze(-1), 0.0)
            m_h, _ = self.mora_gru(self.mora_in(m_in))  # [B, M, D]
            g_pos = torch.arange(G, device=h.device, dtype=h.dtype).view(1, G, 1)
            sf_vs = mora_feats[:, :, 0].unsqueeze(1).to(dtype=h.dtype)  # [B, 1, M]
            sf_ve = mora_feats[:, :, 1].unsqueeze(1).to(dtype=h.dtype)  # [B, 1, M]
            mora_dist = (F.relu(sf_vs - g_pos) + F.relu(g_pos - sf_ve)) + 0.35 * torch.abs(g_pos - sf_vs)
            for xblk in self.mora_xattn:
                h = xblk(h, m_h, mora_dist, mora_pad_mask)

        # Full-Song Beat-Grid Transformer with Beat-Lag Repeat Bias
        use_ckpt = self.training and (G > 3000) and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(
                    blk, h, slot_beats, pad_mask, repeat_mat, use_reentrant=False
                )
            else:
                h = blk(h, slot_beats, pad_mask=pad_mask, repeat_mat=repeat_mat)
        h = self.norm_out(h)

        # Slot-level heads
        state_logits = self.state_head(h)          # [B, G, 4]
        mora_cnt_logits = self.mora_cnt_head(h)    # [B, G, 3]

        if self.use_global_key_context:
            key_ctx, into_vec = self._compute_global_key_and_intonation(hcqt, game_pitch, pad_mask)
            f_pitch = f_pitch + 0.35 * self.key_ctx_proj(key_ctx)
            h = h + 0.25 * self.into_ctx_proj(into_vec).unsqueeze(1)

        # Pitch-equivariant slot pitch head (own + beat-lag partner)
        f_partner = self._gather_partner_pitch(f_pitch, partner_idx, partner_shift)
        fp_cat = torch.cat([f_pitch, f_partner], dim=-1)  # [B, G, 60, 2*C_p]
        pg, pb = self.pitch_film(h).chunk(2, dim=-1)      # [B, G, 2*C_p] each
        fp_mod = fp_cat * (1.0 + 0.3 * torch.tanh(pg).unsqueeze(2)) + 0.3 * pb.unsqueeze(2)
        pitch_logits = self.pitch_scorer(fp_mod).squeeze(-1)  # [B, G, 60]
        # Warm-start residual from fused V6 GAME slot probs
        gp_log = torch.log(game_pitch.mean(dim=2).clamp(min=1e-4))
        pitch_logits = pitch_logits + self.game_log_weight * gp_log

        return {
            "h": h,
            "f_pitch": f_pitch,
            "f_partner": f_partner,
            "state_logits": state_logits,
            "mora_cnt_logits": mora_cnt_logits,
            "pitch_logits": pitch_logits,
        }

    def score_spans(
        self,
        h_song: torch.Tensor,
        f_pitch_song: torch.Tensor,
        f_partner_song: torch.Tensor,
        slot_pitch_logits: torch.Tensor,
        spans: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Vectorized O(1) prefix-sum Span Pitch Refiner Head: `[(g0, g1), ...]` -> `[N, 60]` logits.

        Pools `[early 30%, settled core 50%, tail 20%]` + beat-lag partner evidence across each span
        with zero Python loops over spans!
        """
        G = h_song.shape[0]
        if not spans:
            return torch.zeros((0, N_PITCH), device=h_song.device, dtype=h_song.dtype)

        dev = h_song.device
        sp_arr = torch.tensor(spans, dtype=torch.long, device=dev)  # [N, 2]
        g0 = sp_arr[:, 0].clamp(0, G - 1)
        g1 = torch.maximum(g0 + 1, sp_arr[:, 1].clamp(1, G))
        L = (g1 - g0).float()  # [N]

        def _csum0(x: torch.Tensor) -> torch.Tensor:
            z = torch.zeros((1, *x.shape[1:]), device=dev, dtype=torch.float32)
            return torch.cat([z, torch.cumsum(x.float(), dim=0)], dim=0)

        def _range_mean(cs: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            denom = (b - a).clamp(min=1).float()
            while denom.ndim < cs.ndim:
                denom = denom.unsqueeze(-1)
            return (cs[b] - cs[a]) / denom

        cs_fp = _csum0(f_pitch_song)        # [G+1, 60, C_p]
        cs_part = _csum0(f_partner_song)    # [G+1, 60, C_p]
        cs_h = _csum0(h_song)               # [G+1, D]
        cs_sp = _csum0(slot_pitch_logits)   # [G+1, 60]

        e_len = torch.clamp(torch.round(0.30 * L).long(), min=1)
        t_len = torch.clamp(torch.round(0.20 * L).long(), min=1)
        e_end = torch.where(L <= 1.5, g1, torch.where(L <= 2.5, g0 + 1, torch.minimum(g1, g0 + e_len)))
        t_start = torch.where(L <= 1.5, g0, torch.where(L <= 2.5, g0 + 1, torch.maximum(e_end, g1 - t_len)))
        c_a = torch.where(L <= 1.5, g0, torch.where(L <= 2.5, g0 + 1, torch.where(t_start > e_end, e_end, g0)))
        c_b = torch.where(L <= 1.5, g1, torch.where(L <= 2.5, g1, torch.where(t_start > e_end, t_start, g1)))

        fp_early = _range_mean(cs_fp, g0, e_end).to(dtype=h_song.dtype)
        fp_core = _range_mean(cs_fp, c_a, c_b).to(dtype=h_song.dtype)
        fp_tail = _range_mean(cs_fp, t_start, g1).to(dtype=h_song.dtype)
        fp_part = _range_mean(cs_part, g0, g1).to(dtype=h_song.dtype)
        h_span = _range_mean(cs_h, g0, g1).to(dtype=h_song.dtype)
        dur_t = torch.stack([torch.log(L), torch.clamp(L / 8.0, max=1.0)], dim=-1).to(dtype=h_song.dtype)

        sum_all = cs_sp[g1] - cs_sp[g0]
        first_sp = slot_pitch_logits[g0].float()
        sp_base = torch.where(
            (L >= 2.5).unsqueeze(-1),
            (sum_all - 0.55 * first_sp) / (L - 0.55).clamp(min=1.0).unsqueeze(-1),
            sum_all / L.clamp(min=1.0).unsqueeze(-1),
        ).to(dtype=h_song.dtype)

        fp_3 = torch.cat([fp_early, fp_core, fp_tail], dim=-1)  # [N, 60, 3*C_p]
        sg, sb = self.span_film(torch.cat([h_span, dur_t], dim=-1)).chunk(2, dim=-1)  # [N, 3*C_p]
        fp_3_mod = fp_3 * (1.0 + 0.3 * torch.tanh(sg).unsqueeze(1)) + 0.3 * sb.unsqueeze(1)
        fp_4 = torch.cat([fp_3_mod, fp_part], dim=-1)  # [N, 60, 4*C_p]
        span_logits = self.span_scorer(fp_4).squeeze(-1) + self.span_slot_weight * sp_base
        return span_logits


def load_beat_mora_ensemble(
    ckpt_path: str | Path,
    device: str = "cuda",
) -> tuple[list[BeatMoraFormer], dict[str, Any]]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    arch = ckpt["arch"]
    states = ckpt.get("state_dicts") or [ckpt["state_dict"]]
    models = []
    for sd in states:
        m = BeatMoraFormer(**arch).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        models.append(m)
    return models, ckpt.get("decode_cfg", {})
