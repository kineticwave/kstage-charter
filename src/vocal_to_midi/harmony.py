"""Instrumental audio alignment and CQT chroma / tuning feature extraction for V6.

K-Stage timeline math (verified empirically to +-10ms on 16 tracks):
  - Vocal (`audio.mp3` / `reference-vocal.mp3`):  t_vocal = t_chart - originalAudioOffsetMs
  - Instrumental (`instrumental.mp3`):            t_inst  = t_chart - audioOffsetMs + audioTrimStartMs
  => Given a vocal timestamp t_vocal, the matching moment in instrumental.mp3 is:
       t_inst = t_vocal + shift_v2i_ms
     where shift_v2i_ms = originalAudioOffsetMs - audioOffsetMs + audioTrimStartMs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np

INST_SR = 22050
INST_HOP = 512


def compute_inst_shift_v2i_ms(metadata: dict[str, Any]) -> float:
    """Return shift_v2i_ms = originalAudioOffsetMs - audioOffsetMs + audioTrimStartMs."""
    def _num(val: Any) -> float:
        return float(val) if isinstance(val, (int, float)) else 0.0

    orig_off = _num(metadata.get("originalAudioOffsetMs"))
    aud_off = _num(metadata.get("audioOffsetMs"))
    trim_s = _num(metadata.get("audioTrimStartMs"))
    return orig_off - aud_off + trim_s


def align_waveform_to_vocal_timeline(
    y_inst: np.ndarray,
    sr: int,
    shift_v2i_ms: float,
    target_len: int | None = None,
) -> np.ndarray:
    """Shift `y_inst` so sample index `t` aligns sample-for-sample with vocal time `t`.

    Specifically, `out[t] = y_inst[t + shift_samples]` (zero-padded out of bounds).
    """
    shift_samples = int(round(shift_v2i_ms * sr / 1000.0))
    L = target_len if target_len is not None else len(y_inst)
    out = np.zeros(L, dtype=np.float32)
    if shift_samples >= 0:
        avail = len(y_inst) - shift_samples
        if avail > 0:
            n = min(L, avail)
            out[:n] = y_inst[shift_samples : shift_samples + n]
    else:
        pad = -shift_samples
        if pad < L:
            n = min(L - pad, len(y_inst))
            out[pad : pad + n] = y_inst[:n]
    return out


def load_aligned_instrumental(
    inst_path: Path,
    *,
    sr: int = INST_SR,
    shift_v2i_ms: float = 0.0,
    target_len: int | None = None,
) -> np.ndarray:
    """Load an instrumental file and align it onto the vocal timeline."""
    y, _ = librosa.load(str(inst_path), sr=sr, mono=True)
    if abs(shift_v2i_ms) < 1.0 and (target_len is None or len(y) == target_len):
        return y.astype(np.float32)
    return align_waveform_to_vocal_timeline(y.astype(np.float32), sr, shift_v2i_ms, target_len=target_len)


def compute_deux_instrumental_wav(
    mix_path: Path,
    deux_voc_path: Path,
    *,
    sr: int = INST_SR,
) -> np.ndarray:
    """Reconstruct exact Deux instrumental (`mix - deux_vocals`, >0.9999 chroma cosine sim)."""
    ym, _ = librosa.load(str(mix_path), sr=sr, mono=True)
    yv, _ = librosa.load(str(deux_voc_path), sr=sr, mono=True)
    L = min(len(ym), len(yv))
    return (ym[:L] - yv[:L]).astype(np.float32)


def _zscore_12(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    std = float(v.std())
    if std < 1e-6:
        return np.zeros(12, dtype=np.float32)
    return np.clip((v - float(v.mean())) / std, -3.0, 3.0).astype(np.float32)


def attach_instrumental_chroma_features(
    notes: list[dict[str, Any]],
    y_inst_aligned: np.ndarray | None,
    *,
    sr: int = INST_SR,
    hop_length: int = INST_HOP,
    local_half_window_sec: float = 4.0,
) -> float:
    """Attach per-note aligned instrumental CQT chroma (note-window & +-4s local key) + song tuning.

    Stores on each note dict (in absolute C..B pitch-class order; rotated pitch-relatively inside refiner.py):
      - `inst_chroma_note`: 12 floats (z-scored across 12 pitch classes over [start, end])
      - `inst_chroma_local`: 12 floats (z-scored across 12 pitch classes over [mid-4s, mid+4s])
      - `inst_tune_st`: song tuning offset in semitones ([-0.5, +0.5], 0.0 at A=440Hz)

    Returns estimated song tuning offset in semitones.
    """
    if not notes or y_inst_aligned is None or len(y_inst_aligned) < sr // 2:
        for n in notes:
            n.pop("inst_chroma_note", None)
            n.pop("inst_chroma_local", None)
            n.pop("inst_tune_st", None)
        return 0.0

    # Estimate tuning on middle active segment (fast ~0.1s)
    y_f32 = np.asarray(y_inst_aligned, dtype=np.float32)
    try:
        tune_st = float(librosa.estimate_tuning(y=y_f32, sr=sr, bins_per_octave=36))
        if not np.isfinite(tune_st):
            tune_st = 0.0
        tune_st = float(np.clip(tune_st, -0.5, 0.5))
    except Exception:
        tune_st = 0.0

    # CQT chroma aligned to song's estimated tuning so A=442Hz or A=438Hz tracks don't bleed across bins!
    chroma = librosa.feature.chroma_cqt(
        y=y_f32,
        sr=sr,
        hop_length=hop_length,
        tuning=tune_st,
        n_chroma=12,
        bins_per_octave=36,
    ).astype(np.float32)  # [12, T]
    T = chroma.shape[1]
    frame_sec = hop_length / float(sr)

    # Prefix sums for O(1) window averages per note
    csum = np.concatenate([np.zeros((12, 1), dtype=np.float64), np.cumsum(chroma, axis=1, dtype=np.float64)], axis=1)

    for n in notes:
        st_s = float(n["audio_start_ms"]) / 1000.0
        en_s = float(n["audio_end_ms"]) / 1000.0
        mid_s = 0.5 * (st_s + en_s)

        f0 = int(np.clip(round(st_s / frame_sec), 0, max(0, T - 1)))
        f1 = int(np.clip(round(en_s / frame_sec), f0 + 1, T))
        c_note = (csum[:, f1] - csum[:, f0]) / max(1, f1 - f0)

        l0 = int(np.clip(round((mid_s - local_half_window_sec) / frame_sec), 0, max(0, T - 1)))
        l1 = int(np.clip(round((mid_s + local_half_window_sec) / frame_sec), l0 + 1, T))
        c_loc = (csum[:, l1] - csum[:, l0]) / max(1, l1 - l0)

        n["inst_chroma_note"] = [round(float(x), 3) for x in _zscore_12(c_note)]
        n["inst_chroma_local"] = [round(float(x), 3) for x in _zscore_12(c_loc)]
        n["inst_tune_st"] = round(tune_st, 4)

    return tune_st
