"""Japanese kana -> HubertFA romaji mora conversion and ONNX forced alignment."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
HUBERTFA_REPO = ROOT / "third_party/HubertFA"
if str(HUBERTFA_REPO) not in sys.path:
    sys.path.insert(0, str(HUBERTFA_REPO))

from tools.decoder import AlignmentDecoder  # noqa: E402
from tools.g2p import DictionaryG2P  # noqa: E402

# 2-char kana digraphs (hiragana) -> HubertFA japanese_dict_full.txt keys
DIGRAPHS: dict[str, str] = {
    "きゃ": "kya", "きぃ": "kyi", "きゅ": "kyu", "きぇ": "kye", "きょ": "kyo",
    "しゃ": "sha", "しぃ": "shi", "しゅ": "shu", "しぇ": "she", "しょ": "sho",
    "ちゃ": "cha", "ちぃ": "chi", "ちゅ": "chu", "ちぇ": "che", "ちょ": "cho",
    "にゃ": "nya", "にぃ": "nyi", "にゅ": "nyu", "にぇ": "nye", "にょ": "nyo",
    "ひゃ": "hya", "ひぃ": "hyi", "ひゅ": "hyu", "ひぇ": "hye", "ひょ": "hyo",
    "みゃ": "mya", "みぃ": "myi", "みゅ": "myu", "みぇ": "mye", "みょ": "myo",
    "りゃ": "rya", "りぃ": "ryi", "りゅ": "ryu", "りぇ": "rye", "りょ": "ryo",
    "ぎゃ": "gya", "ぎぃ": "gyi", "ぎゅ": "gyu", "ぎぇ": "gye", "ぎょ": "gyo",
    "じゃ": "ja",  "じぃ": "ji",  "じゅ": "ju",  "じぇ": "je",  "じょ": "jo",
    "ぢゃ": "ja",  "ぢぃ": "ji",  "ぢゅ": "ju",  "ぢぇ": "je",  "ぢょ": "jo",
    "びゃ": "bya", "びぃ": "byi", "びゅ": "byu", "びぇ": "bye", "びょ": "byo",
    "ぴゃ": "pya", "ぴぃ": "pyi", "ぴゅ": "pyu", "ぴぇ": "pye", "ぴょ": "pyo",
    "ふぁ": "fa",  "ふぃ": "fi",  "ふぇ": "fe",  "ふぉ": "fo",
    "てぃ": "ti",  "てゅ": "tyu", "でぃ": "di",  "でゅ": "dyu",
    "とぅ": "tu",  "どぅ": "du",
    "うぁ": "wa",  "うぃ": "wi",  "うぇ": "we",  "うぉ": "wo",
    "つぁ": "tsa", "つぃ": "tsi", "つぇ": "tse", "つぉ": "tso",
    "くぁ": "kwa", "くぃ": "kwi", "くぇ": "kwe", "くぉ": "kwo",
    "ぐぁ": "gwa", "ぐぃ": "gwi", "ぐぇ": "gwe", "ぐぉ": "gwo",
    "ゔぁ": "va",  "ゔぃ": "vi",  "ゔぇ": "ve",  "ゔぉ": "vo",
    "ちぁ": "cha", "しぁ": "sha", "すぃ": "si",  "ずぃ": "zi",
}

MONOGRAPHS: dict[str, str] = {
    "あ": "a",  "い": "i",  "う": "u",  "え": "e",  "お": "o",
    "ぁ": "a",  "ぃ": "i",  "ぅ": "u",  "ぇ": "e",  "ぉ": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi","す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi","つ": "tsu","て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo", "ゃ": "ya", "ゅ": "yu", "ょ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "wi", "ゑ": "we", "を": "o",  "ん": "n",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "de": "de", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ゔ": "vu",
}


def katakana_to_hiragana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


JA_NUCLEUS_PHONEMES: set[str] = {
    "ja/a", "ja/i", "ja/u", "ja/e", "ja/o", "ja/N",
    "a", "i", "u", "e", "o", "N",
    # English vowels (in case mixed-EN dictionary is ever used)
    "en/aa", "en/ae", "en/ah", "en/ao", "en/aw", "en/ax", "en/ay",
    "en/eh", "en/er", "en/ey", "en/ih", "en/iy", "en/ow", "en/oy",
    "en/uh", "en/uw",
}


def kana_to_mora_pairs(text: str) -> list[tuple[str, str]]:
    """Convert Japanese hiragana/katakana string into (original_kana, romaji_mora) pairs."""
    hira = katakana_to_hiragana(text)
    pairs: list[tuple[str, str]] = []
    i = 0
    n = len(hira)
    while i < n:
        ch = hira[i]
        if ch in ("ー", "〜", "～"):
            # Prolonged vowel -> repeat previous vowel if possible
            if pairs and pairs[-1][1][-1] in "aiueo":
                pairs.append((text[i], pairs[-1][1][-1]))
            i += 1
            continue
        if i + 1 < n and hira[i : i + 2] in DIGRAPHS:
            pairs.append((text[i : i + 2], DIGRAPHS[hira[i : i + 2]]))
            i += 2
            continue
        if ch in MONOGRAPHS:
            pairs.append((text[i], MONOGRAPHS[ch]))
        i += 1
    return pairs


def kana_to_romaji_moras(text: str) -> list[str]:
    """Convert Japanese hiragana/katakana string into HubertFA romaji mora tokens."""
    return [romaji for _, romaji in kana_to_mora_pairs(text)]


class HubertFAJapaneseAligner:
    def __init__(
        self,
        model_dir: Path = ROOT / "models/HubertFA/1218_hfa_model_new_dict",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.vocab = json.loads((self.model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        mel_cfg = self.config["mel_spec_config"]
        self.sr: int = int(mel_cfg["sample_rate"])
        self.hop_size: int = int(mel_cfg["hop_size"])
        self.frame_sec: float = self.hop_size / self.sr

        self.g2p = DictionaryG2P(language="ja", dict_path=self.model_dir / "japanese_dict_full.txt")
        self.decoder = AlignmentDecoder(
            vocab=self.vocab,
            sample_rate=self.sr,
            hop_size=self.hop_size,
        )

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(str(self.model_dir / "model.onnx"), opts, providers=providers)
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _infer_logits_chunked(
        self,
        wav: np.ndarray,
        chunk_sec: float = 30.0,
        overlap_sec: float = 5.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run HuBERT ONNX in overlapping windows to avoid O(T^2) GPU OOM on full songs."""
        pad_samples = int(0.5 * self.sr)
        padded_frames = round(pad_samples / self.hop_size)
        total_frames = int((len(wav) + 0.5) / self.hop_size)

        if len(wav) / self.sr <= chunk_sec + overlap_sec:
            padded = np.concatenate([np.zeros(pad_samples, dtype=np.float32), wav.astype(np.float32)])
            outs = dict(zip(self.output_names, self.session.run(self.output_names, {"waveform": [padded]})))
            return (
                outs["ph_frame_logits"][:, :, padded_frames : padded_frames + total_frames],
                outs["ph_edge_logits"][:, padded_frames : padded_frames + total_frames],
            )

        chunk_samples = int(chunk_sec * self.sr)
        ov_samples = int(overlap_sec * self.sr)
        step_samples = chunk_samples - 2 * ov_samples
        assert step_samples > 0

        vocab_size = self.vocab["vocab_size"]
        full_frame = np.zeros((1, vocab_size, total_frames), dtype=np.float32)
        full_edge = np.zeros((1, total_frames), dtype=np.float32)
        filled = np.zeros(total_frames, dtype=bool)

        pos = 0
        n_samples = len(wav)
        while pos < n_samples:
            win_start = max(0, pos - ov_samples)
            win_end = min(n_samples, pos + step_samples + ov_samples)
            seg = wav[win_start:win_end].astype(np.float32)
            # Prepend 0.5s silence at the very beginning, or keep real left context
            left_pad = pad_samples if win_start == 0 else 0
            if left_pad:
                seg_in = np.concatenate([np.zeros(left_pad, dtype=np.float32), seg])
            else:
                seg_in = seg

            outs = dict(zip(self.output_names, self.session.run(self.output_names, {"waveform": [seg_in]})))
            fl = outs["ph_frame_logits"]
            el = outs["ph_edge_logits"]

            pad_f = round(left_pad / self.hop_size)
            fl = fl[:, :, pad_f:]
            el = el[:, pad_f:]

            # Keep region: [keep_start, keep_end) in global sample coords
            keep_s = 0 if pos == 0 else pos
            keep_e = n_samples if (pos + step_samples >= n_samples) else (pos + step_samples)

            loc_f0 = round((keep_s - win_start) / self.hop_size)
            glob_f0 = round(keep_s / self.hop_size)
            glob_f1 = min(total_frames, round(keep_e / self.hop_size))
            n_copy = min(glob_f1 - glob_f0, fl.shape[2] - loc_f0)
            if n_copy > 0:
                full_frame[:, :, glob_f0 : glob_f0 + n_copy] = fl[:, :, loc_f0 : loc_f0 + n_copy]
                full_edge[:, glob_f0 : glob_f0 + n_copy] = el[:, loc_f0 : loc_f0 + n_copy]
                filled[glob_f0 : glob_f0 + n_copy] = True

            if pos + step_samples >= n_samples:
                break
            pos += step_samples

        return full_frame, full_edge

    def align(self, audio_path: Path, kana_text: str) -> list[dict[str, Any]]:
        """Force-align kana_text to audio_path; returns per-mora word + vowel onset/offset dicts."""
        pairs = kana_to_mora_pairs(kana_text)
        if not pairs:
            return []
        moras = [romaji for _, romaji in pairs]
        ph_seq, word_seq, ph_idx_to_word_idx = self.g2p(" ".join(moras))
        # Guard against any phoneme missing from vocab
        valid_vocab = self.vocab["vocab"]
        keep_ph, keep_map = [], []
        for ph, widx in zip(ph_seq, ph_idx_to_word_idx):
            if ph in valid_vocab:
                if keep_ph and keep_ph[-1] == "SP" and ph == "SP":
                    continue
                keep_ph.append(ph)
                keep_map.append(widx)
        ph_seq, ph_idx_to_word_idx = keep_ph, keep_map

        wav, _ = librosa.load(str(audio_path), sr=self.sr, mono=True)
        wav_len = len(wav) / self.sr
        ph_frame_logits, ph_edge_logits = self._infer_logits_chunked(wav)

        words, _ = self.decoder.decode(
            ph_frame_logits=ph_frame_logits,
            ph_edge_logits=ph_edge_logits,
            wav_length=wav_len,
            ph_seq=ph_seq,
            word_seq=word_seq,
            ph_idx_to_word_idx=ph_idx_to_word_idx,
        )

        # Match aligned words back to original kana tokens in order
        results: list[dict[str, Any]] = []
        pair_cursor = 0
        for w in words:
            if w.text in ("SP", "AP"):
                continue
            kana_tok = ""
            while pair_cursor < len(pairs):
                k_tok, r_tok = pairs[pair_cursor]
                pair_cursor += 1
                if r_tok == w.text:
                    kana_tok = k_tok
                    break

            phs = [
                {"text": p.text, "start": float(p.start), "end": float(p.end)}
                for p in w.phonemes
            ]
            # Extract pitched nucleus (vowel / moraic N) onset & offset
            nuclei = [p for p in phs if p["text"] in JA_NUCLEUS_PHONEMES]
            if nuclei:
                vowel_start = nuclei[0]["start"]
                vowel_end = nuclei[-1]["end"]
            else:
                vowel_start = float(w.start)
                vowel_end = float(w.end)

            results.append({
                "word": w.text,
                "kana": kana_tok,
                "start": float(w.start),
                "end": float(w.end),
                "vowel_start": vowel_start,
                "vowel_end": vowel_end,
                "consonant_lead_ms": round((vowel_start - float(w.start)) * 1000.0, 1),
                "phonemes": phs,
            })
        return results


if __name__ == "__main__":
    import sys as _sys

    slug = _sys.argv[1] if len(_sys.argv) > 1 else "3041"
    kana = (ROOT / f"data/processed/{slug}/lyrics_kana.txt").read_text(encoding="utf-8").strip()
    wav = ROOT / f"data/separated/roformer_karaoke_1pass/{slug}.wav"
    aligner = HubertFAJapaneseAligner()
    t0 = time.time()
    words = aligner.align(wav, kana)
    print(f"Aligned {len(words)} moras in {time.time() - t0:.2f}s. First 10:")
    for w in words[:10]:
        print(" ", w)
