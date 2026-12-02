"""CLI entrypoint: Full-mix audio (+ optional Japanese kanji/kana lyrics) -> MIDI + K-Stage backup JSON.

Usage:
  PYTHONPATH=src uv run python scripts/transcribe.py song.mp3 \
      --lyrics lyrics.txt \
      --out-dir outputs/my_song \
      --title "My Song" --artist "Artist"
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from audio_separator.separator import Separator

from vocal_to_midi.align_ja import HubertFAJapaneseAligner
from vocal_to_midi.game_soft import DEFAULT_V6_EMA_CKPTS
from vocal_to_midi.kstage import export_notes_to_kstage_backup, write_notes_to_midi
from vocal_to_midi.lyrics_ja import RawLyricsAcousticAligner
from vocal_to_midi.separate import MODEL_KARAOKE_MEL
from vocal_to_midi.tempo import detect_tempo_map
from vocal_to_midi.v7_pipeline import V7DecodeConfig, transcribe_v7_from_separated

ROOT = Path(__file__).resolve().parents[1]
VOCAL_MODELS_DIR = Path.home() / ".local/share/vocal-models"


def _encode_mp3(src: Path, dst: Path, bitrate: str = "320k") -> None:
    """Copy MP3 directly or encode WAV/FLAC/MP4 to 320k MP3 via ffmpeg."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".mp3":
        shutil.copy2(src, dst)
        return
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vn", "-c:a", "libmp3lame", "-b:a", bitrate, str(dst)],
        check=True,
    )


def separate_single_track(audio_path: Path, work_dir: Path, out_dir: Path) -> tuple[Path, Path | None, Path | None]:
    """Produce (lead_karaoke_wav, hyperace_v2_flac, instrumental_mp3) for a single input song.

    Uses optional local Deux/HyperACE models in ~/.local/share/vocal-models if present;
    otherwise runs Mel-Band RoFormer Karaoke directly via audio-separator.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    dk_wav = work_dir / "lead_karaoke.wav"
    ha_flac = work_dir / "vocals_hyperace.flac"
    inst_mp3 = out_dir / "instrumental.mp3"
    voc_mp3 = out_dir / "vocals.mp3"
    tmp_sep = work_dir / "_sep_tmp"
    tmp_sep.mkdir(parents=True, exist_ok=True)

    use_local = (VOCAL_MODELS_DIR / "deux/model.ckpt").exists() and (VOCAL_MODELS_DIR / ".venv/bin/python").exists()
    karaoke_input = audio_path
    inst_src: Path | None = None
    voc_src: Path | None = None

    if use_local:
        vm_py = str(VOCAL_MODELS_DIR / ".venv/bin/python")
        runner = str(VOCAL_MODELS_DIR / "run_roformer.py")
        deux_dir = work_dir / "deux"
        deux_dir.mkdir(parents=True, exist_ok=True)
        deux_voc = deux_dir / f"{audio_path.stem} - Vocals (Deux).flac"
        deux_inst = deux_dir / f"{audio_path.stem} - Instrumental (Deux).flac"
        if not deux_voc.exists() or not deux_inst.exists():
            print("[1/3] Running Deux vocal + instrumental isolation...", flush=True)
            subprocess.run(
                [vm_py, runner, "deux", str(audio_path), "--stems", "both", "--output-dir", str(deux_dir)],
                check=True,
            )
        karaoke_input = deux_voc
        voc_src = deux_voc
        inst_src = deux_inst
        if not ha_flac.exists() and (VOCAL_MODELS_DIR / "hyperace-v2/model.ckpt").exists():
            print("[2/3] Running HyperACE v2 vocal isolation...", flush=True)
            subprocess.run([vm_py, runner, "hyperace-v2", str(audio_path), "--output", str(ha_flac)], check=True)

    if not dk_wav.exists():
        print("[3/3] Running Mel-Band RoFormer Karaoke (lead vocal isolation)...", flush=True)
        sep = Separator(
            model_file_dir=str(ROOT / "models/audio-separator"),
            output_dir=str(tmp_sep),
            output_format="WAV",
            output_single_stem="Vocals" if inst_src is not None else None,
            use_autocast=True,
            mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 4, "overlap": 2, "pitch_shift": 0},
        )
        sep.load_model(model_filename=MODEL_KARAOKE_MEL)
        files = sep.separate(str(karaoke_input))
        for f in files:
            p = tmp_sep / f if not Path(f).is_absolute() else Path(f)
            if "(Vocals)" in p.name or len(files) == 1:
                shutil.move(str(p), str(dk_wav))
            elif inst_src is None and "(Instrumental)" in p.name:
                inst_src = p

    if voc_src is None:
        voc_src = dk_wav
    if voc_src.exists() and not voc_mp3.exists():
        print("Encoding clean vocals.mp3 (320k)...", flush=True)
        _encode_mp3(voc_src, voc_mp3)
    if inst_src is not None and inst_src.exists() and not inst_mp3.exists():
        print("Encoding clean instrumental.mp3 (320k)...", flush=True)
        _encode_mp3(inst_src, inst_mp3)

    return dk_wav, (ha_flac if ha_flac.exists() else None), (inst_mp3 if inst_mp3.exists() else None)


def _check_required_checkpoints() -> tuple[Path | None, Path | None]:
    v71_ckpt = ROOT / "models/beat_mora_former_v71.pt"
    v70_ckpt = ROOT / "models/beat_mora_former_v7.pt"
    missing: list[str] = []
    if not v71_ckpt.exists() and not v70_ckpt.exists():
        missing.append(f"  - {v71_ckpt} (and/or {v70_ckpt})")
    for sz, p in DEFAULT_V6_EMA_CKPTS.items():
        if not Path(p).exists():
            missing.append(f"  - {p} (GAME {sz} EMA checkpoint)")
    hfa_dir = ROOT / "models/HubertFA"
    if not hfa_dir.exists() or not any(hfa_dir.iterdir()):
        missing.append(f"  - {hfa_dir} (run `uv run python scripts/setup_models.py`)")
    if missing:
        raise FileNotFoundError(
            "Missing required V7.1 BeatMoraFormer model checkpoints:\n"
            + "\n".join(missing)
            + "\nSee README.md for setup and weight download instructions."
        )
    return (v70_ckpt if v70_ckpt.exists() else None), (v71_ckpt if v71_ckpt.exists() else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe full-mix song (+ optional Japanese lyrics) to MIDI + K-Stage JSON.")
    parser.add_argument("audio", type=Path, help="Input full-mix audio (.mp3/.wav/.flac)")
    parser.add_argument("--lyrics", type=Path, default=None, help="Raw Japanese kanji/kana/mixed-English lyrics file (supports inline ruby like 逢引(ノクターン))")
    parser.add_argument("--lyrics-kana", type=Path, default=None, help="Pre-converted hiragana/katakana lyrics file")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--artist", type=str, default="")
    parser.add_argument("--bpm", type=float, default=None, help="Override auto-detected BPM for beat-grid transcription")
    parser.add_argument("--beat-offset-ms", type=float, default=0.0, help="First downbeat timestamp in ms (used with --bpm)")
    parser.add_argument("--tempo-map-json", type=Path, default=None, help="Optional K-Stage editor backup or mapJson to borrow tempoMap from")
    parser.add_argument("--no-structure", action="store_true", help="Skip Bayesian repeated-melody structure consensus")
    parser.add_argument("--force-triplet", action="store_true", help="Force 1/3 triplet-primary beat grid")
    parser.add_argument("--key", type=str, default="")
    parser.add_argument("--language", type=str, default="ja")
    parser.add_argument("--keep-stems", action="store_true", help="Keep intermediate separated vocal stems in out-dir/stems")
    args = parser.parse_args()

    v70_ckpt, v71_ckpt = _check_required_checkpoints()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.audio.stem
    title = args.title or stem
    raw_lyrics = args.lyrics.read_text(encoding="utf-8").strip() if args.lyrics else None
    kana = args.lyrics_kana.read_text(encoding="utf-8").strip() if args.lyrics_kana else None

    if args.tempo_map_json is not None:
        raw_tm = json.loads(args.tempo_map_json.read_text(encoding="utf-8"))
        mj = raw_tm.get("mapJson", raw_tm)
        bpm_changes = (mj.get("tempoMap") or {}).get("bpmChanges") or [{"startMs": 0, "bpm": 120.0}]
    elif args.bpm is not None:
        bpm_changes = [{"startMs": round(args.beat_offset_ms), "bpm": args.bpm}]
    else:
        print("[0/3] Auto-detecting BPM & beat offset (beat_this)...", flush=True)
        bpm_changes, tinfo = detect_tempo_map(args.audio)
        print(
            f"Auto-detected tempoMap: BPM={tinfo['bpm']}, startMs={tinfo['start_ms']} "
            f"(coherence={tinfo['coherence']}, p80={tinfo['p80_drift_ms']}ms)",
            flush=True,
        )
        if tinfo["coherence"] < 0.70:
            print("  Warning: variable/rubato tempo detected; consider supplying --tempo-map-json for best grid alignment.", flush=True)
    out_bpm = float(bpm_changes[0]["bpm"]) if bpm_changes else 120.0

    def _run_and_save(dk_wav: Path, ha_flac: Path | None, inst_mp3: Path | None) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"Using V7.1 Multi-Resolution BeatMoraFormer (v71={v71_ckpt is not None}, v70={v70_ckpt is not None}, "
            "4-key TTA + Soft GAME Span Pitch + Bayesian Structure)...",
            flush=True,
        )
        hfa_aligner = HubertFAJapaneseAligner()
        hfa_words: list[dict] = []
        ateji_report = None
        if raw_lyrics:
            raw_aligner = RawLyricsAcousticAligner(hfa_aligner)
            ares = raw_aligner.align_raw_lyrics(dk_wav, raw_lyrics)
            hfa_words = ares["aligned_words"]
            ateji_report = {
                "disambiguations": ares["disambiguations"],
                "ateji_warnings": ares["ateji_warnings"],
            }
            if ares["disambiguations"]:
                print(f"Auto-disambiguated {len(ares['disambiguations'])} readings:", flush=True)
                for d in ares["disambiguations"]:
                    print(f"  t={d['time_sec']:6.1f}s | {d['surface']} : {d['from_kana']} -> {d['to_kana']} (+{d['score_gain']:.2f})", flush=True)
            if ares["ateji_warnings"]:
                print(f"Flagged {len(ares['ateji_warnings'])} possible ateji/unusual readings (review recommended):", flush=True)
                for a in ares["ateji_warnings"][:12]:
                    print(f"  t={a['time_sec']:6.1f}s | {a['surface']:8s} | G2P={a['g2p_kana']:8s} | Heard={a['heard_kana']:10s} (mismatch={a['mismatch']:.2f})", flush=True)
        elif kana:
            hfa_words = hfa_aligner.align(dk_wav, kana)

        v7_cfg = V7DecodeConfig(
            bayesian_struct_beta=0.0 if args.no_structure else 0.28,
        )
        voc_mp3 = args.out_dir / "vocals.mp3"
        notes, v7_info = transcribe_v7_from_separated(
            dk_wav,
            ha_flac,
            deux_voc_path=voc_mp3 if voc_mp3.exists() else None,
            inst_path=inst_mp3,
            bpm_changes=bpm_changes,
            hfa_words=hfa_words,
            is_triplet=True if args.force_triplet else None,
            language=args.language,
            v7_ckpt=v70_ckpt,
            v71_ckpt=v71_ckpt,
            hfa_aligner=hfa_aligner,
            cfg=v7_cfg,
            device=device,
        )
        print(f"V7.1 BeatMoraFormer decode complete: {v7_info}", flush=True)
        _save_outputs(
            args.out_dir,
            stem,
            notes,
            hfa_words,
            title,
            args.artist,
            out_bpm,
            bpm_changes,
            args.key,
            args.language,
            time.time() - t0,
            ateji_report,
            inst_mp3,
        )

    # Copy/encode full-mix input as audio.mp3 in out-dir so the K-Stage upload bundle is self-contained
    audio_mp3 = args.out_dir / "audio.mp3"
    if not audio_mp3.exists():
        _encode_mp3(args.audio, audio_mp3)

    if args.keep_stems:
        dk_wav, ha_flac, inst_mp3 = separate_single_track(args.audio, args.out_dir / "stems", args.out_dir)
        _run_and_save(dk_wav, ha_flac, inst_mp3)
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="kstage_stems_"))
        try:
            dk_wav, ha_flac, inst_mp3 = separate_single_track(args.audio, tmp_dir, args.out_dir)
            _run_and_save(dk_wav, ha_flac, inst_mp3)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _save_outputs(
    out_dir: Path,
    stem: str,
    notes: list[dict],
    hfa_words: list[dict],
    title: str,
    artist: str,
    bpm: float,
    bpm_changes: list[dict] | None,
    key: str,
    language: str,
    elapsed: float,
    ateji_report: dict | None = None,
    inst_mp3: Path | None = None,
) -> None:
    mid_path = out_dir / f"{stem}.mid"
    json_path = out_dir / f"{stem}.json"
    ks_path = out_dir / f"{stem}_kstage_backup.json"

    write_notes_to_midi(notes, mid_path)
    json_path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    export_notes_to_kstage_backup(
        notes, ks_path, slug=stem, title=title, artist=artist, language=language, bpm=bpm, bpm_changes=bpm_changes, key=key
    )
    if hfa_words:
        (out_dir / f"{stem}_hubertfa.json").write_text(json.dumps(hfa_words, ensure_ascii=False, indent=2), encoding="utf-8")
    if ateji_report is not None:
        (out_dir / f"{stem}_ateji_report.json").write_text(json.dumps(ateji_report, ensure_ascii=False, indent=2), encoding="utf-8")

    n_ly = sum(1 for n in notes if n.get("sung_text"))
    print(f"\nDone in {elapsed:.1f}s! {len(notes)} notes ({n_ly} with aligned lyrics):", flush=True)
    print(f"  Full-mix audio:   {out_dir / 'audio.mp3'}")
    if (out_dir / "vocals.mp3").exists():
        print(f"  Vocals only:      {out_dir / 'vocals.mp3'}")
    if inst_mp3:
        print(f"  Instrumental:     {inst_mp3}")
    print(f"  K-Stage backup:   {ks_path}")
    print(f"  MIDI:             {mid_path}")
    if ateji_report is not None:
        print(f"  Ateji report:     {out_dir / f'{stem}_ateji_report.json'}")


if __name__ == "__main__":
    main()
