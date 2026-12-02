"""Standardized mir_eval + karaoke-practical evaluation harness for vocal-to-MIDI."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import mido
import mir_eval
import numpy as np


@dataclass
class TrackMetrics:
    slug: str
    title: str
    split: str
    gt_notes: int
    pred_notes: int
    note_count_ratio: float
    # Standard mir_eval (onset_tolerance=0.05s, pitch_tolerance=50 cents, offset_ratio=0.2)
    con_50_f1: float
    conp_50_f1: float
    conpoff_50_f1: float
    # MIR-ST500 common singing tolerance (onset_tolerance=0.10s)
    con_100_f1: float
    conp_100_f1: float
    conpoff_100_f1: float
    # Precision / Recall breakdown for COnP (50ms) & COnPOff (50ms)
    conp_50_p: float
    conp_50_r: float
    conpoff_50_p: float
    conpoff_50_r: float
    # Diagnostic timing bias (median pred_onset - gt_onset in ms on matched notes)
    median_onset_shift_ms: float
    # Sokuon (っ)-lenient diagnostic F1 (excludes unmatched standalone っ GT notes)
    sokuon_gt_notes: int = 0
    conp_50_f1_sokuon: float = 0.0
    conpoff_50_f1_sokuon: float = 0.0


def midi_to_hz(midi: np.ndarray) -> np.ndarray:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def load_gt_notes(track_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    gt = json.loads((track_dir / "ground_truth.json").read_text(encoding="utf-8"))
    notes = gt["notes_main"]
    intervals = np.array(
        [[n["audio_start_ms"] / 1000.0, n["audio_end_ms"] / 1000.0] for n in notes],
        dtype=np.float64,
    )
    pitches_midi = np.array([float(n["midi"]) for n in notes], dtype=np.float64)
    return intervals, pitches_midi, gt


def load_midi_notes(midi_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load note intervals (seconds) and MIDI pitches from any standard MIDI file."""
    mid = mido.MidiFile(str(midi_path))
    tpq = mid.ticks_per_beat
    tempo = 500_000  # default 120 BPM

    merged = mido.merge_tracks(mid.tracks)
    cur_sec = 0.0
    active: dict[int, float] = {}
    notes: list[tuple[float, float, int]] = []

    for msg in merged:
        cur_sec += mido.tick2second(msg.time, tpq, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            if msg.note in active:
                start = active.pop(msg.note)
                if cur_sec > start:
                    notes.append((start, cur_sec, msg.note))
            active[msg.note] = cur_sec
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                start = active.pop(msg.note)
                if cur_sec > start:
                    notes.append((start, cur_sec, msg.note))

    notes.sort(key=lambda x: (x[0], x[2]))
    if not notes:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    intervals = np.array([[s, e] for s, e, _ in notes], dtype=np.float64)
    pitches = np.array([float(p) for _, _, p in notes], dtype=np.float64)
    return intervals, pitches


def evaluate_notes(
    ref_intervals: np.ndarray,
    ref_midi: np.ndarray,
    est_intervals: np.ndarray,
    est_midi: np.ndarray,
    *,
    slug: str = "",
    title: str = "",
    split: str = "",
    ref_sung_texts: list[str] | None = None,
) -> TrackMetrics:
    gt_n = len(ref_intervals)
    pr_n = len(est_intervals)
    if gt_n == 0 or pr_n == 0:
        return TrackMetrics(
            slug=slug, title=title, split=split, gt_notes=gt_n, pred_notes=pr_n,
            note_count_ratio=0.0,
            con_50_f1=0.0, conp_50_f1=0.0, conpoff_50_f1=0.0,
            con_100_f1=0.0, conp_100_f1=0.0, conpoff_100_f1=0.0,
            conp_50_p=0.0, conp_50_r=0.0, conpoff_50_p=0.0, conpoff_50_r=0.0,
            median_onset_shift_ms=0.0,
        )

    ref_hz = midi_to_hz(ref_midi)
    est_hz = midi_to_hz(est_midi)

    # 50ms onset tolerance (standard mir_eval)
    p_on50, r_on50, f_on50, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, est_intervals, est_hz,
        onset_tolerance=0.05, pitch_tolerance=12000.0, offset_ratio=None,
    )
    p_onp50, r_onp50, f_onp50, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, est_intervals, est_hz,
        onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=None,
    )
    p_onpoff50, r_onpoff50, f_onpoff50, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, est_intervals, est_hz,
        onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=0.2, offset_min_tolerance=0.05,
    )

    # 100ms onset tolerance (MIR-ST500 singing voice benchmark standard)
    _, _, f_on100, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, est_intervals, est_hz,
        onset_tolerance=0.10, pitch_tolerance=12000.0, offset_ratio=None,
    )
    _, _, f_onp100, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, est_intervals, est_hz,
        onset_tolerance=0.10, pitch_tolerance=50.0, offset_ratio=None,
    )
    _, _, f_onpoff100, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, est_intervals, est_hz,
        onset_tolerance=0.10, pitch_tolerance=50.0, offset_ratio=0.2, offset_min_tolerance=0.05,
    )

    # Diagnostic onset shift on matched notes (within 100ms & 50 cents)
    matching = mir_eval.transcription.match_notes(
        ref_intervals, ref_hz, est_intervals, est_hz,
        onset_tolerance=0.10, pitch_tolerance=50.0, offset_ratio=None,
    )
    if matching:
        shifts_ms = [(est_intervals[j, 0] - ref_intervals[i, 0]) * 1000.0 for i, j in matching]
        med_shift = float(np.median(shifts_ms))
    else:
        med_shift = 0.0

    # Sokuon (っ)-lenient diagnostic: don't penalize unmatched standalone っ/ッ GT notes
    sokuon_gt_count = 0
    f_onp50_sok = float(f_onp50)
    f_onpoff50_sok = float(f_onpoff50)
    if ref_sung_texts is not None and len(ref_sung_texts) == gt_n:
        is_sokuon = np.array([t.strip() in ("っ", "ッ") for t in ref_sung_texts], dtype=bool)
        sokuon_gt_count = int(is_sokuon.sum())
        if sokuon_gt_count > 0:
            matched_onp = {
                i for i, _ in mir_eval.transcription.match_notes(
                    ref_intervals, ref_hz, est_intervals, est_hz,
                    onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=None,
                )
            }
            keep_mask = (~is_sokuon) | np.array([i in matched_onp for i in range(gt_n)], dtype=bool)
            if keep_mask.any():
                _, _, f_onp50_sok, _ = mir_eval.transcription.precision_recall_f1_overlap(
                    ref_intervals[keep_mask], ref_hz[keep_mask], est_intervals, est_hz,
                    onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=None,
                )
                _, _, f_onpoff50_sok, _ = mir_eval.transcription.precision_recall_f1_overlap(
                    ref_intervals[keep_mask], ref_hz[keep_mask], est_intervals, est_hz,
                    onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=0.2, offset_min_tolerance=0.05,
                )

    return TrackMetrics(
        slug=slug,
        title=title,
        split=split,
        gt_notes=gt_n,
        pred_notes=pr_n,
        note_count_ratio=round(pr_n / gt_n, 3),
        con_50_f1=round(float(f_on50), 4),
        conp_50_f1=round(float(f_onp50), 4),
        conpoff_50_f1=round(float(f_onpoff50), 4),
        con_100_f1=round(float(f_on100), 4),
        conp_100_f1=round(float(f_onp100), 4),
        conpoff_100_f1=round(float(f_onpoff100), 4),
        conp_50_p=round(float(p_onp50), 4),
        conp_50_r=round(float(r_onp50), 4),
        conpoff_50_p=round(float(p_onpoff50), 4),
        conpoff_50_r=round(float(r_onpoff50), 4),
        median_onset_shift_ms=round(med_shift, 1),
        sokuon_gt_notes=sokuon_gt_count,
        conp_50_f1_sokuon=round(float(f_onp50_sok), 4),
        conpoff_50_f1_sokuon=round(float(f_onpoff50_sok), 4),
    )


ROOT = Path(__file__).resolve().parents[2]


def evaluate_predictions_dir(
    pred_dir: Path,
    processed_dir: Path = ROOT / "data/processed",
    splits_filter: list[str] | None = None,
) -> dict[str, Any]:
    splits_file = ROOT / "configs/splits.json"
    if not splits_file.exists():
        splits_file = processed_dir / "splits.json"
    splits_data = json.loads(splits_file.read_text(encoding="utf-8"))
    results: list[TrackMetrics] = []

    for split_name, slugs in splits_data["splits"].items():
        if splits_filter and split_name not in splits_filter:
            continue
        for slug in slugs:
            midi_path = pred_dir / f"{slug}.mid"
            if not midi_path.exists():
                continue
            ref_int, ref_midi, gt = load_gt_notes(processed_dir / slug)
            est_int, est_midi = load_midi_notes(midi_path)
            m = evaluate_notes(
                ref_int, ref_midi, est_int, est_midi,
                slug=slug, title=gt["title"], split=split_name,
                ref_sung_texts=[n.get("sung_text", "") for n in gt["notes_main"]],
            )
            results.append(m)

    def _avg(items: list[TrackMetrics]) -> dict[str, float]:
        if not items:
            return {}
        keys = [
            "con_50_f1", "conp_50_f1", "conpoff_50_f1",
            "con_100_f1", "conp_100_f1", "conpoff_100_f1",
            "conp_50_f1_sokuon", "conpoff_50_f1_sokuon",
            "note_count_ratio", "median_onset_shift_ms",
        ]
        return {k: round(float(np.mean([getattr(x, k) for x in items])), 4) for k in keys}

    summary = {
        "n_evaluated": len(results),
        "by_split": {
            sp: _avg([x for x in results if x.split == sp])
            for sp in splits_data["splits"]
            if any(x.split == sp for x in results)
        },
        "clean_all": _avg([x for x in results if x.split in ("dev", "test")]),
        "tracks": [asdict(x) for x in results],
    }
    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        # Self-test: evaluate ground_truth_audio_time.mid against itself -> should be 1.0000
        proc = ROOT / "data/processed"
        ref_int, ref_midi, gt = load_gt_notes(proc / "3041")
        est_int, est_midi = load_midi_notes(proc / "3041/ground_truth_audio_time.mid")
        m = evaluate_notes(ref_int, ref_midi, est_int, est_midi, slug="3041", title=gt["title"], split="dev")
        print("Self-test (GT vs GT MIDI):", json.dumps(asdict(m), indent=2))
    else:
        pred_dir = Path(sys.argv[1])
        res = evaluate_predictions_dir(pred_dir)
        print(json.dumps(res["by_split"], indent=2))
        print("clean_all:", json.dumps(res["clean_all"], indent=2))
