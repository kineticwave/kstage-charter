# kstage-charter

Beat-grid native **Lead Vocal Melody Transcription & Japanese Karaoke Charting** pipeline (**V7.1 Multi-Resolution `BeatMoraFormer`**), turning full-mix audio + raw Japanese (or mixed-English) lyrics into ready-to-upload [K-Stage](https://utau.link) bundles and standard MIDI.

---

## Architecture

```text
Full Mix Audio (.mp3 / .wav / .flac)  +  Raw Kanji / Kana Lyrics
   │
   ├──▶ Stage 0: Auto-BPM & Downbeat Detection (beat_this)
   ├──▶ Stage 1: Lead Vocal & Instrumental Isolation (Mel-Band RoFormer Karaoke)
   ├──▶ Stage 2: Raw Kanji G2P + Acoustic Reading Disambiguation + HubertFA Alignment (ONNX)
   ├──▶ Stage 3: Multimodal Beat-Grid Feature Extraction
   │      • Dual-Resolution 36-bpo 3-Stem HCQT (V7.0 512ms + V7.1 sharp 96ms/192ms)
   │      • Un-truncated PyTorch bf16 Fine-Tuned GAME S/M/L Soft Boundaries & 257-Bin Pitch Posteriors
   │      • HubertFA Phonetic Curves + Beat-Lag Structural Repeat Matrix
   │
   ▼  Stage 4: V7.1 Multi-Resolution BeatMoraFormer (6-Seed Ensemble + 4-Key Pitch-Equivariant TTA)
      • Calibrated Beat-Grid Viterbi Decoding + Off-Lyric Gate + 100% Lyric-Preserving Global DP
      • Soft GAME Span Pitch Fusion + Singer Intonation Calibration
      • Bayesian Soft Structural Pitch Consensus across Repeated Sections
   │
   ▼  Output Bundle
Clean audio.mp3 / vocals.mp3 / instrumental.mp3 + K-Stage Backup JSON (lyricSchemaVersion: 3) + MIDI + Ateji Report
```

---

## Benchmarks

Evaluated with `mir_eval` against manually-charted K-Stage ground truth (`COn50`: onset F1 ±50ms, `COnP50`: onset+pitch ±50¢ F1, `COnPOff50`: onset+pitch+offset F1, `Ex5`: exact pitch+onset within ±5ms on grid, `OffG`: off-grid notes). All held-out `test` sets are strictly unseen during training and hyperparameter tuning.

| Model / Eval Mode | Split | Tracks | COn50 | COnP50 | COnPOff50 | Lyric Cov. | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **V7.1 Multi-Res `BeatMoraFormer`** (GT BPM) | `val_orig10` | 10 | **0.9786** | **0.9544** | **0.8905** | 100.0% | Ex5: 85.5% \| OffG=0 |
| **V7.1 Multi-Res `BeatMoraFormer`** (GT BPM) | `val_gold14` | 14 | **0.9661** | **0.9444** | **0.8697** | 100.0% | Ex5: 83.9% \| OffG=0 |
| **V7.1 Multi-Res Zero-Config** (Full-Mix + Raw Kanji + Auto-BPM) | `test_orig4` | 4 | **0.9706** | **0.9465** | **0.8713** | 100.0% | Ex5: 84.4% \| OffG=0 |
| **V7.1 Multi-Res Expanded Unseen Benchmark** | `test_gold` | 22 | **0.9507** | **0.9170** | **0.8399** | 100.0% | Ex5: 80.0% \| OffG=0 |

---

## Quickstart

### 1. Clone & install dependencies
```bash
git clone https://github.com/kineticwave/kstage-charter.git
cd kstage-charter
uv sync
```
*(Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and `ffmpeg`. On Linux with an NVIDIA GPU, `uv sync` installs CUDA PyTorch and `onnxruntime-gpu`.)*

### 2. Download models & third-party inference repos
```bash
uv run python scripts/setup_models.py
```
This automatically:
- Clones `openvpi/GAME` and `wolfgitpr/HubertFA` into `third_party/`
- Downloads the `HubertFA` ONNX model into `models/HubertFA/`
- Downloads the fine-tuned V7.1 `BeatMoraFormer` checkpoints (`models/beat_mora_former_v71.pt`, `models/beat_mora_former_v7.pt`) and V6 GAME S/M/L EMA backbones from the [`v7.1.0` GitHub Release](https://github.com/kineticwave/kstage-charter/releases/tag/v7.1.0) (~762 MB total)

*(Mel-Band RoFormer Karaoke and `beat_this` auto-download on first transcription run.)*

---

## Transcribing a Song

Supply a **full-mix audio file** (`.mp3`/`.wav`/`.flac`) and **raw kanji/kana/mixed-English lyrics** (inline furigana like `逢引(ノクターン)` is supported):

```bash
PYTHONPATH=src uv run python scripts/transcribe.py path/to/song.mp3 \
  --lyrics path/to/raw_kanji_lyrics.txt \
  --out-dir outputs/my_song \
  --title "Song Title" \
  --artist "Artist"
```

Optional overrides: `--lyrics-kana`, `--bpm`, `--beat-offset-ms`, `--tempo-map-json`, `--force-triplet`, `--no-structure`, `--keep-stems`.

**Output bundle in `--out-dir`:**
- `audio.mp3` — full-mix track (320k MP3)
- `vocals.mp3` — separated lead vocals (320k MP3, sample-aligned)
- `instrumental.mp3` — separated instrumental (320k MP3, sample-aligned)
- `<stem>_kstage_backup.json` — K-Stage editor backup (`lyricSchemaVersion: 3`, 100% lyric-preserving kanji `displayGroups` + multi-atom moras)
- `<stem>.mid` — lead vocal MIDI
- `<stem>_ateji_report.json` — auto-disambiguated kanji readings & flagged unusual *ateji* with timestamps

---

## Training & Evaluation Pipeline (V7.1)

To reproduce training from a local K-Stage dataset matching `configs/splits_gold_v2.json`:

1. **Binarize 3-view karaoke stems for GAME fine-tuning:**
   ```bash
   PYTHONPATH=src uv run python scripts/binarize_kstage_game_v6.py
   ```
2. **Fine-tune V6 GAME-{small, medium, large} EMA backbones:**
   ```bash
   PYTHONPATH=src uv run python scripts/train_game_v6.py
   ```
3. **Extract V7.0 & V7.1 multimodal beat-grid tensors:**
   ```bash
   PYTHONPATH=src uv run python scripts/extract_v7_beat_tensors.py
   PYTHONPATH=src uv run python scripts/extract_v71_sharp_hcqt.py
   ```
4. **Train 3-seed `BeatMoraFormer` ensembles (V7.0 and V7.1):**
   ```bash
   PYTHONPATH=src uv run python scripts/train_beat_mora_former.py
   ```
5. **Run locked validation & held-out evaluation suite:**
   ```bash
   PYTHONPATH=src uv run python scripts/eval_v7_final.py
   ```

---

## Project Layout

```text
configs/
  splits_gold_v2.json          # 752 gold solo-JP track split manifest (702 train / locked val & test)
scripts/
  setup_models.py              # Clone GAME + HubertFA, download HubertFA ONNX & v7.1.0 model weights
  transcribe.py                # Zero-config V7.1 production CLI (Full Mix + Lyrics -> K-Stage bundle)
  binarize_kstage_game_v6.py   # FLAC karaoke separation + 3-view V6 GAME binarizer
  train_game_v6.py             # Fine-tune V6 GAME-{small, medium, large} EMA checkpoints
  extract_v7_beat_tensors.py   # V7.0 multimodal beat-grid tensor extractor
  extract_v71_sharp_hcqt.py    # V7.1 sharp variable-Q 36-bpo HCQT extractor
  train_beat_mora_former.py    # Multi-seed V7 / V7.1 BeatMoraFormer trainer
  eval_v7_final.py             # Locked V7.1 validation & held-out benchmark runner
src/vocal_to_midi/
  v7_pipeline.py               # End-to-end V7.1 BeatMoraFormer + Soft GAME Span Pitch + Bayesian Structure
  beat_mora_former.py          # BeatMoraFormer (Pitch-Equivariant ConvNeXt + Dual-RoPE + Span Pitch Head)
  beat_mora_features.py        # Multimodal beat-grid slot tensors (GpuCqt36 + soft GAME + HubertFA + beat-lag)
  semi_markov_decoder.py       # Beat-grid Viterbi / Semi-Markov decoder + 4-key pitch-equivariant TTA
  game_soft.py                 # Un-truncated PyTorch bf16 GAME S/M/L soft-boundary & 257-bin pitch extractor
  align_ja.py                  # Japanese kana -> HubertFA ONNX forced aligner
  lyrics_ja.py                 # Raw Kanji/Mixed-EN G2P, acoustic reading disambiguator & ateji detector
  lyric_align_dp.py            # 100% lyric-preserving global monotonic DP mora-to-note aligner
  harmony.py                   # Vocal<->instrumental alignment, tuning & pitch-relative CQT chroma
  tempo.py                     # Zero-config beat_this BPM & downbeat offset detector
  separate.py                  # Mel-Band RoFormer Karaoke lead vocal isolation
  quantize.py                  # Beat-grid math & quantization helpers
  structure.py                 # Repeated-melody section discovery & consensus helpers
  kstage.py                    # K-Stage mapJson parser, lyricV3 backup exporter & SMF MIDI writer
  evaluate.py                  # Standardized mir_eval + karaoke diagnostic harness
```
