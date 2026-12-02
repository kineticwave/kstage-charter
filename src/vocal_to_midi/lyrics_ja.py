"""Exp 4: Raw Kanji / Mixed-English Lyrics -> Singing G2P, Acoustic Reading Disambiguation,
Unknown Ateji Detection, and Mixed JA/EN HubertFA Forced Alignment.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fugashi
import librosa
import numpy as np

from vocal_to_midi.align_ja import (
    DIGRAPHS,
    JA_NUCLEUS_PHONEMES,
    MONOGRAPHS,
    HubertFAJapaneseAligner,
    kana_to_mora_pairs,
    katakana_to_hiragana,
)

ROOT = Path(__file__).resolve().parents[2]

EN_VOWELS: set[str] = {
    "aa", "ae", "ah", "ao", "aw", "ax", "ay",
    "eh", "er", "ey", "ih", "iy", "ow", "oy",
    "uh", "uw",
}

# Genuine Japanese kun/on/poetic alternate readings for ambiguous kanji words (low disambig margin).
SONG_ALT_READINGS: dict[str, list[str]] = {
    "永遠": ["えいえん", "とわ"],
    "永久": ["えいきゅう", "とわ"],
    "運命": ["うんめい", "さだめ"],
    "宿命": ["しゅくめい", "さだめ"],
    "明日": ["あした", "あす"],
    "昨日": ["きのう", "さくじつ"],
    "今日": ["きょう", "いま"],
    "現在": ["げんざい", "いま"],
    "瞬間": ["しゅんかん", "とき", "いま"],
    "時間": ["じかん", "とき"],
    "時代": ["じだい", "とき"],
    "時": ["とき", "じ"],
    "音": ["おと", "ね"],
    "空": ["そら", "から"],
    "風": ["かぜ", "ふう"],
    "紅": ["くれない", "あか", "べに"],
    "蒼": ["あお", "そう"],
    "碧": ["あお", "みどり"],
    "金色": ["きんいろ", "こんじき"],
    "銀色": ["ぎんいろ", "しろがね"],
    "刃": ["は", "やいば"],
    "傍": ["そば", "かたわら"],
    "側": ["そば", "がわ"],
    "頬": ["ほほ", "ほお"],
    "頬杖": ["ほおづえ", "ほほづえ"],
    "私": ["わたし", "あたし", "ぼく"],
    "僕": ["ぼく", "わたし"],
    "君": ["きみ", "あなた"],
    "貴方": ["あなた", "きみ"],
    "夜": ["よる", "よ"],
    "何": ["なに", "なん"],
    "何処": ["どこ", "いずこ"],
    "誰": ["だれ", "た"],
    "一人": ["ひとり", "いちにん"],
    "二人": ["ふたり", "ににん"],
    "宇宙": ["うちゅう", "そら"],
    "銀河": ["ぎんが", "そら"],
    "星空": ["ほしぞら", "そら"],
    "翼": ["つばさ", "はね"],
    "羽": ["はね", "つばさ"],
    "炎": ["ほのお", "ひ"],
    "焔": ["ほのお", "ほむら"],
    "瞳": ["ひとみ", "め"],
    "眼": ["め", "ひとみ"],
    "身体": ["からだ", "しんたい"],
    "体": ["からだ", "たい"],
    "本当": ["ほんとう", "ほんと"],
    "永遠に": ["えいえんに", "とわに"],
    "路": ["みち", "じ", "ろ"],
    "言う": ["いう", "ゆう"],
    "言っ": ["いっ", "ゆっ"],
    "行く": ["いく", "ゆく"],
    "行っ": ["いっ", "ゆっ"],
    "抱く": ["だく", "いだく"],
    "抱き": ["だき", "いだき"],
    "抱い": ["だい", "いだい"],
    "抱え": ["かかえ", "だえ"],
    "開く": ["ひらく", "あく"],
    "開き": ["ひらき", "あき"],
    "開け": ["あけ", "ひらけ"],
    "廻る": ["めぐる", "まわる"],
    "廻り": ["めぐり", "まわり"],
    "紡ぐ": ["つむぐ", "つなぐ"],
    "零れ": ["こぼれ", "おち"],
    "逆引": ["さかび", "ぎゃくび", "ぎゃくひ"],
    "逆引く": ["さかびく", "ぎゃくびく", "ぎゃくひく"],
    "末": ["すえ", "はて"],
    "果て": ["はて", "すえ"],
}

# Katakana/loanword ateji alternatives (require a higher acoustic margin to avoid false triggers).
LOANWORD_ALT_READINGS: dict[str, list[str]] = {
    "世界": ["わーるど"],
    "未来": ["あした", "ふゅーちゃー"],
    "星": ["すたー"],
    "月": ["むーん"],
    "光": ["らいと"],
    "夢": ["どりーむ"],
    "心": ["はーと"],
    "愛": ["らぶ"],
    "恋": ["らぶ"],
    "涙": ["てぃあーず"],
    "記憶": ["めもりー"],
    "奇跡": ["みらくる"],
    "秘密": ["しーくれっと"],
    "物語": ["すとーりー"],
    "旋律": ["めろでぃ"],
    "魔法": ["まじっく"],
    "扉": ["どあ"],
    "鍵": ["きー"],
    "声": ["ぼいす"],
    "約束": ["ぷろみす"],
    "笑顔": ["すまいる"],
}

# Inline ruby patterns: 逢引(ノクターン), 逢引（ノクターン）, 逢引《ノクターン》, 逢引[ノクターン]
RUBY_PATTERN = re.compile(
    r"([\u4e00-\u9fff々〆ヶ]+)\s*(?:\(([^()\n]+)\)|（([^（）\n]+)）|《([^《》\n]+)》|\[([^\[\]\n]+)\])"
)

# Reverse mapping from HubertFA ja phonemes -> readable hiragana for unconstrained ateji decoding
_JA_CV_TO_HIRA: dict[tuple[str, str], str] = {
    ("k", "a"): "か", ("k", "i"): "き", ("k", "u"): "く", ("k", "e"): "け", ("k", "o"): "こ",
    ("s", "a"): "さ", ("s", "i"): "し", ("s", "u"): "す", ("s", "e"): "せ", ("s", "o"): "そ",
    ("sh", "a"): "しゃ", ("sh", "i"): "し", ("sh", "u"): "しゅ", ("sh", "e"): "しぇ", ("sh", "o"): "しょ",
    ("t", "a"): "た", ("t", "i"): "てぃ", ("t", "u"): "とぅ", ("t", "e"): "て", ("t", "o"): "と",
    ("ch", "a"): "ちゃ", ("ch", "i"): "ち", ("ch", "u"): "ちゅ", ("ch", "e"): "ちぇ", ("ch", "o"): "ちょ",
    ("ts", "a"): "つぁ", ("ts", "i"): "つぃ", ("ts", "u"): "つ", ("ts", "e"): "つぇ", ("ts", "o"): "つぉ",
    ("n", "a"): "な", ("n", "i"): "に", ("n", "u"): "ぬ", ("n", "e"): "ね", ("n", "o"): "の",
    ("h", "a"): "は", ("h", "i"): "ひ", ("h", "u"): "ふ", ("h", "e"): "へ", ("h", "o"): "ほ",
    ("f", "a"): "ふぁ", ("f", "i"): "ふぃ", ("f", "u"): "ふ", ("f", "e"): "ふぇ", ("f", "o"): "ふぉ",
    ("m", "a"): "ま", ("m", "i"): "み", ("m", "u"): "む", ("m", "e"): "め", ("m", "o"): "も",
    ("y", "a"): "や", ("y", "i"): "い", ("y", "u"): "ゆ", ("y", "e"): "いぇ", ("y", "o"): "よ",
    ("r", "a"): "ら", ("r", "i"): "り", ("r", "u"): "る", ("r", "e"): "れ", ("r", "o"): "ろ",
    ("w", "a"): "わ", ("w", "i"): "うぃ", ("w", "u"): "う", ("w", "e"): "うぇ", ("w", "o"): "を",
    ("g", "a"): "が", ("g", "i"): "ぎ", ("g", "u"): "ぐ", ("g", "e"): "げ", ("g", "o"): "ご",
    ("z", "a"): "ざ", ("z", "i"): "じ", ("z", "u"): "ず", ("z", "e"): "ぜ", ("z", "o"): "ぞ",
    ("j", "a"): "じゃ", ("j", "i"): "じ", ("j", "u"): "じゅ", ("j", "e"): "じぇ", ("j", "o"): "じょ",
    ("d", "a"): "だ", ("d", "i"): "でぃ", ("d", "u"): "どぅ", ("d", "e"): "で", ("d", "o"): "ど",
    ("b", "a"): "ば", ("b", "i"): "び", ("b", "u"): "ぶ", ("b", "e"): "べ", ("b", "o"): "ぼ",
    ("p", "a"): "ぱ", ("p", "i"): "ぴ", ("p", "u"): "ぷ", ("p", "e"): "ぺ", ("p", "o"): "ぽ",
    ("v", "a"): "ゔぁ", ("v", "i"): "ゔぃ", ("v", "u"): "ゔ", ("v", "e"): "ゔぇ", ("v", "o"): "ゔぉ",
    ("ky", "a"): "きゃ", ("ky", "u"): "きゅ", ("ky", "o"): "きょ",
    ("ny", "a"): "にゃ", ("ny", "u"): "にゅ", ("ny", "o"): "にょ",
    ("hy", "a"): "ひゃ", ("hy", "u"): "ひゅ", ("hy", "o"): "ひょ",
    ("my", "a"): "みゃ", ("my", "u"): "みゅ", ("my", "o"): "みょ",
    ("ry", "a"): "りゃ", ("ry", "u"): "りゅ", ("ry", "o"): "りょ",
    ("gy", "a"): "ぎゃ", ("gy", "u"): "ぎゅ", ("gy", "o"): "ぎょ",
    ("by", "a"): "びゃ", ("by", "u"): "びゅ", ("by", "o"): "びょ",
    ("py", "a"): "ぴゃ", ("py", "u"): "ぴゅ", ("py", "o"): "ぴょ",
}
_JA_V_TO_HIRA = {"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お", "N": "ん"}


@dataclass
class LyricToken:
    surface: str
    lang: str  # "ja" or "en"
    primary_kana: str  # hiragana for ja, lowercase word for en
    alt_readings: list[str] = field(default_factory=list)
    line_idx: int = 0
    subline_idx: int = 0
    has_kanji: bool = False
    is_explicit_ruby: bool = False


def has_kanji(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff々]", text))


def has_ascii_alpha(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def _split_kana_mora_surfaces(kana_surface: str) -> list[tuple[str, str]]:
    """Split a pure hiragana/katakana string into (surface_mora, hiragana_mora) pairs,
    preserving original katakana/hiragana characters and keeping sokuon (`っ`/`ッ`) attached
    as its own leading item so callers can emit separate K-Stage displayGroups."""
    hira = katakana_to_hiragana(kana_surface)
    out: list[tuple[str, str]] = []
    i = 0
    n = len(kana_surface)
    while i < n:
        if i + 1 < n and hira[i : i + 2] in DIGRAPHS:
            out.append((kana_surface[i : i + 2], hira[i : i + 2]))
            i += 2
        else:
            out.append((kana_surface[i], hira[i]))
            i += 1
    return out


def split_surface_to_minimal_spans(surface: str, reading_hira: str) -> list[tuple[str, str]]:
    """Decompose a Japanese token into minimal K-Stage displayGroup spans:
      - Pure kanji runs stay atomic (e.g. `夏`, `陽炎`, `月白炎`, `失`, `仰`, `見`)
      - Mixed kanji+okurigana splits off every kana mora (e.g. `仰ぎ見る` -> `仰(あお), ぎ(ぎ), 見(み), る(る)`)
      - Pure kana words split into 1 mora per displayGroup (e.g. `ヒトツ` -> `ヒ(ひ), ト(と), ツ(つ)`)
    Returns list of (display_surface, sub_reading_hiragana).
    """
    if not surface:
        return []
    # Pure kanji (no kana)
    if not re.search(r"[\u3040-\u309f\u30a0-\u30ffー〜～]", surface):
        return [(surface, reading_hira)]

    # Pure kana (no kanji)
    if not has_kanji(surface):
        m_pairs = _split_kana_mora_surfaces(surface)
        if len(m_pairs) == 1:
            return [(surface, reading_hira)]
        # Verify joined hiragana matches reading (ignoring prolonged mark / wa-ha particles)
        joined_h = "".join(h for _, h in m_pairs)
        if joined_h == reading_hira or joined_h.replace("っ", "") == reading_hira.replace("っ", ""):
            return m_pairs
        # Even if reading slightly differs (e.g. katakana prolonged vowel), still split per mora
        return m_pairs

    # Mixed kanji + kana: split into alternating kanji runs vs kana runs and anchor kana in reading_hira
    runs = re.findall(r"[\u4e00-\u9fff々〆ヶ]+|[^\u4e00-\u9fff々〆ヶ]+", surface)
    run_types = [has_kanji(r) for r in runs]  # True = kanji, False = kana
    # Locate each kana anchor sequentially in reading_hira
    pos = 0
    matched: list[tuple[str, str, bool]] = []  # (run_surf, sub_reading, is_kanji)
    ok = True
    for idx, (r_surf, is_k) in enumerate(zip(runs, run_types)):
        if is_k:
            # Find next kana anchor (if any) to bound this kanji run's reading
            next_k_idx = next((j for j in range(idx + 1, len(runs)) if not run_types[j]), None)
            if next_k_idx is None:
                # Kanji run at end of word gets the remainder
                if pos >= len(reading_hira):
                    ok = False
                    break
                matched.append((r_surf, reading_hira[pos:], True))
                pos = len(reading_hira)
            else:
                anchor_h = katakana_to_hiragana(runs[next_k_idx])
                # Leave at least 1 char for this kanji run
                found = reading_hira.find(anchor_h, pos + 1)
                if found < 0:
                    ok = False
                    break
                matched.append((r_surf, reading_hira[pos:found], True))
                pos = found
        else:
            anchor_h = katakana_to_hiragana(r_surf)
            if reading_hira.startswith(anchor_h, pos):
                matched.append((r_surf, anchor_h, False))
                pos += len(anchor_h)
            else:
                ok = False
                break

    if not ok or pos != len(reading_hira):
        return [(surface, reading_hira)]

    # Expand each kana run into minimal 1-mora spans; keep each kanji run atomic
    out: list[tuple[str, str]] = []
    for r_surf, r_read, is_k in matched:
        if is_k:
            out.append((r_surf, r_read))
        else:
            out.extend(_split_kana_mora_surfaces(r_surf))
    return out


def load_cmudict(dict_path: Path) -> dict[str, list[str]]:
    cmu: dict[str, list[str]] = {}
    with dict_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            word, phs = line.split("\t", 1)
            word = word.strip().lower()
            # Keep base pronunciation (skip word(1) variants unless base missing)
            base = re.sub(r"\(\d+\)$", "", word)
            if base not in cmu:
                cmu[base] = [p for p in phs.strip().split(" ") if p]
    return cmu


def segment_concat_english(text: str, cmu: dict[str, list[str]]) -> list[str]:
    """Split concatenated lowercase ASCII text (e.g. 'amuletinmypreciousdays') via DP over CMUdict."""
    s = re.sub(r"[^a-z']", "", text.lower())
    if not s:
        return []
    if s in cmu:
        return [s]
    n = len(s)
    # DP maximizing coverage with fewest words
    dp: list[tuple[int, int, int]] = [(10**9, 10**9, -1)] * (n + 1)
    dp[0] = (0, 0, -1)
    for i in range(n):
        if dp[i][0] >= 10**9:
            continue
        matched_any = False
        for j in range(min(n, i + 16), i, -1):
            sub = s[i:j]
            if sub in cmu and (len(sub) > 1 or sub in ("a", "i")):
                cand = (dp[i][0], dp[i][1] + 1, i)
                if cand[:2] < dp[j][:2]:
                    dp[j] = cand
                matched_any = True
        if not matched_any:
            cand = (dp[i][0] + 1, dp[i][1] + 1, i)
            if cand[:2] < dp[i + 1][:2]:
                dp[i + 1] = cand
    words: list[str] = []
    cur = n
    while cur > 0:
        prev = dp[cur][2]
        if prev < 0:
            break
        words.append(s[prev:cur])
        cur = prev
    words.reverse()
    # Merge consecutive single-char OOV fallbacks
    merged: list[str] = []
    for w in words:
        if merged and len(w) == 1 and w not in ("a", "i") and merged[-1] not in cmu:
            merged[-1] += w
        else:
            merged.append(w)
    return merged


def split_en_phonemes_to_syllables(word: str, phones: list[str]) -> list[tuple[str, list[str]]]:
    """Split an English word's CMUdict phoneme list into syllable-like units (1 vowel nucleus each)."""
    vowel_pos = [i for i, p in enumerate(phones) if p in EN_VOWELS]
    if len(vowel_pos) <= 1:
        return [(word, [f"en/{p}" for p in phones])]
    # Partition consonants between vowels: assign last consonant before each vowel as its onset
    cuts = [0]
    for k in range(1, len(vowel_pos)):
        prev_v, cur_v = vowel_pos[k - 1], vowel_pos[k]
        # Give up to 1 onset consonant to the next syllable
        cut = max(prev_v + 1, cur_v - 1)
        cuts.append(cut)
    cuts.append(len(phones))
    n_syl = len(cuts) - 1
    # Approximate display chunks of the English word
    syllables: list[tuple[str, list[str]]] = []
    for s_idx in range(n_syl):
        c0, c1 = cuts[s_idx], cuts[s_idx + 1]
        # Label first syllable with full word (or hyphenated parts) for clean display
        label = word if s_idx == 0 else f"-{word[min(len(word)-1, (s_idx * len(word)) // n_syl):]}"
        syllables.append((label, [f"en/{p}" for p in phones[c0:c1]]))
    return syllables


def fallback_en_to_ja_kana(word: str) -> str:
    """Rough fallback for OOV English words not in CMUdict."""
    # Simple vowel/consonant mapping so nothing is silently dropped
    table = {"a": "あ", "e": "え", "i": "い", "o": "お", "u": "う"}
    out = [table[ch] for ch in word.lower() if ch in table]
    return "".join(out) or "あ"


class JapaneseLyricG2P:
    """Contextual Japanese + Mixed-English singing G2P preserving display surface boundaries."""

    def __init__(self, model_dir: Path = ROOT / "models/HubertFA/1218_hfa_model_new_dict") -> None:
        self.tagger = fugashi.Tagger()
        self.cmu = load_cmudict(model_dir / "ds_cmudict-07b.txt")
        self.ja_dict: dict[str, list[str]] = {}
        with (model_dir / "japanese_dict_full.txt").open("r", encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    k, v = line.strip().split("\t", 1)
                    self.ja_dict[k.strip()] = [f"ja/{p}" for p in v.strip().split(" ") if p]

    def tokenize_lyrics(self, raw_text: str) -> list[LyricToken]:
        """Parse raw kanji/kana/mixed-English lyrics (with optional inline ruby) into LyricTokens.

        Preserves exact formatting structure for K-Stage export:
          - `line_idx`: increments on every non-empty newline (maps to K-Stage page breaks)
          - `subline_idx`: increments on inline whitespace within a line (maps to K-Stage line breaks)
        """
        tokens: list[LyricToken] = []
        page_idx = 0
        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # First split out explicit inline ruby like 逢引(ノクターン) without breaking space before '('
            pos = 0
            segments: list[tuple[str, str | None]] = []
            for m in RUBY_PATTERN.finditer(line):
                if m.start() > pos:
                    segments.append((line[pos : m.start()], None))
                surf = m.group(1)
                ruby = next(g for g in m.groups()[1:] if g is not None)
                segments.append((surf, ruby.strip()))
                pos = m.end()
            if pos < len(line):
                segments.append((line[pos:], None))

            subline_idx = 0
            has_emitted_on_line = False
            for seg_text, explicit_ruby in segments:
                if explicit_ruby is not None:
                    tokens.append(
                        LyricToken(
                            surface=seg_text,
                            lang="ja",
                            primary_kana=katakana_to_hiragana(explicit_ruby),
                            alt_readings=[],
                            line_idx=page_idx,
                            subline_idx=subline_idx,
                            has_kanji=True,
                            is_explicit_ruby=True,
                        )
                    )
                    has_emitted_on_line = True
                    continue
                # Split plain segments by inline whitespace so every space/tab/ideographic-space increments subline_idx
                ws_parts = re.split(r"([ \t\u3000]+)", seg_text)
                for chunk in ws_parts:
                    if not chunk:
                        continue
                    if chunk.isspace():
                        if has_emitted_on_line:
                            subline_idx += 1
                        continue
                    before_n = len(tokens)
                    self._tokenize_plain_segment(chunk, page_idx, subline_idx, tokens)
                    if len(tokens) > before_n:
                        has_emitted_on_line = True
            if has_emitted_on_line:
                page_idx += 1
        return tokens

    def _tokenize_plain_segment(self, text: str, line_idx: int, subline_idx: int, tokens: list[LyricToken]) -> None:
        # Split ASCII English runs cleanly from Japanese runs
        parts = re.split(r"([A-Za-z][A-Za-z'\-]*[A-Za-z]|[A-Za-z])", text)
        for part in parts:
            if not part or part.isspace():
                continue
            if has_ascii_alpha(part):
                for raw_w in re.findall(r"[A-Za-z']+", part):
                    for ew in segment_concat_english(raw_w, self.cmu):
                        tokens.append(
                            LyricToken(
                                surface=ew,
                                lang="en",
                                primary_kana=ew,
                                line_idx=line_idx,
                                subline_idx=subline_idx,
                                has_kanji=False,
                            )
                        )
                continue

            # Run MeCab/UniDic on the Japanese span in context!
            for w in self.tagger(part):
                surf = w.surface
                if not surf or surf.isspace():
                    continue
                # Skip pure punctuation / symbols
                if re.fullmatch(r"[\s\.,!?;:\"'「」『』（）()\[\]・…―\-~～〜、。！？♪♫★☆]+", surf):
                    continue
                if re.fullmatch(r"[\u3040-\u309f\u30a0-\u30ffー〜～]+", surf):
                    kana = katakana_to_hiragana(surf)
                    if w.feature.pos1 == "助詞" and surf == "は":
                        kana = "わ"
                    elif w.feature.pos1 == "助詞" and surf == "へ":
                        kana = "え"
                    tokens.append(
                        LyricToken(
                            surface=surf,
                            lang="ja",
                            primary_kana=kana,
                            line_idx=line_idx,
                            subline_idx=subline_idx,
                            has_kanji=False,
                        )
                    )
                    continue

                raw_k = w.feature.kana or w.feature.pron or surf
                kana = katakana_to_hiragana(raw_k)
                # Natural singing-Japanese normalizations
                if surf == "私" and kana == "わたくし":
                    kana = "わたし"
                elif surf == "君" and kana == "くん":
                    kana = "きみ"
                elif surf == "頬" and kana in ("ほお", "つら"):
                    kana = "ほほ"
                elif surf == "傍" and kana == "がわ":
                    kana = "そば"

                alts: list[str] = []
                if surf in SONG_ALT_READINGS:
                    alts = [r for r in SONG_ALT_READINGS[surf] if r != kana]
                # Also check 1-char kanji stem + okurigana (e.g. 抱い -> だい/いだい)
                elif len(surf) >= 2 and surf[0] in SONG_ALT_READINGS and not has_kanji(surf[1:]):
                    okuri = katakana_to_hiragana(surf[1:])
                    for base_r in SONG_ALT_READINGS[surf[0]]:
                        cand = base_r + okuri
                        if cand != kana:
                            alts.append(cand)

                tokens.append(
                    LyricToken(
                        surface=surf,
                        lang="ja",
                        primary_kana=kana,
                        alt_readings=alts,
                        line_idx=line_idx,
                        subline_idx=subline_idx,
                        has_kanji=has_kanji(surf),
                    )
                )

    def token_to_units(self, tok: LyricToken, reading_override: str | None = None) -> list[dict[str, Any]]:
        """Convert a LyricToken into alignment units (mora for JA, syllable for EN), each with phonemes."""
        if tok.lang == "en":
            w = tok.surface.lower()
            if w in self.cmu:
                syls = split_en_phonemes_to_syllables(tok.surface, self.cmu[w])
                return [
                    {"text": lbl, "kana": lbl, "phonemes": phs, "lang": "en"}
                    for lbl, phs in syls
                ]
            # Fallback for OOV English word
            kana = fallback_en_to_ja_kana(w)
        else:
            kana = reading_override if reading_override is not None else tok.primary_kana

        pairs = kana_to_mora_pairs(kana)
        units: list[dict[str, Any]] = []
        for k_tok, r_tok in pairs:
            phs = self.ja_dict.get(r_tok)
            if not phs:
                continue
            units.append({"text": r_tok, "kana": k_tok, "phonemes": phs, "lang": "ja"})
        return units


def decode_unconstrained_ja_kana(
    ph_frame_logits: np.ndarray,
    id_to_ph: dict[int, str],
    ja_ids: np.ndarray,
    f0: int,
    f1: int,
) -> str:
    """Decode unconstrained argmax Japanese phonemes over frames [f0:f1] into readable hiragana."""
    if f1 <= f0:
        return ""
    sub = ph_frame_logits[0, ja_ids, f0:f1]  # [n_ja, T_sub]
    best_local = np.argmax(sub, axis=0)
    raw_seq = [id_to_ph[int(ja_ids[idx])] for idx in best_local]
    # Run-length collapse requiring >= 2 frames for vowels / >= 1 for consonants
    collapsed: list[str] = []
    i = 0
    while i < len(raw_seq):
        j = i + 1
        while j < len(raw_seq) and raw_seq[j] == raw_seq[i]:
            j += 1
        ph = raw_seq[i]
        run_len = j - i
        if ph != "SP" and (run_len >= 2 or ph.startswith("ja/")):
            p = ph.split("/")[-1]
            if not collapsed or collapsed[-1] != p:
                collapsed.append(p)
        i = j

    # Convert phoneme stream to hiragana
    out: list[str] = []
    i = 0
    while i < len(collapsed):
        p = collapsed[i]
        if p in _JA_V_TO_HIRA:
            out.append(_JA_V_TO_HIRA[p])
            i += 1
        elif i + 1 < len(collapsed) and (p, collapsed[i + 1]) in _JA_CV_TO_HIRA:
            out.append(_JA_CV_TO_HIRA[(p, collapsed[i + 1])])
            i += 2
        else:
            i += 1
    return "".join(out)


class RawLyricsAcousticAligner:
    """End-to-end Exp 4 aligner:
      Raw Kanji/EN lyrics -> G2P -> HubertFA GPU logits (1 pass)
      -> Multi-reading acoustic disambiguation
      -> Unknown ateji detection & acoustic kana decoding
      -> Final mora/syllable vowel-onset alignment + kanji display metadata.
    """

    def __init__(self, aligner: HubertFAJapaneseAligner | None = None) -> None:
        self.aligner = aligner or HubertFAJapaneseAligner()
        self.g2p = JapaneseLyricG2P(self.aligner.model_dir)
        self.vocab = self.aligner.vocab["vocab"]
        self.id_to_ph = {v: k for k, v in self.vocab.items() if k != "" and not k.startswith("<")}
        self.id_to_ph[0] = "SP"
        self.ja_ids = np.array(
            [0] + [vid for ph, vid in self.vocab.items() if ph.startswith("ja/")],
            dtype=np.int64,
        )

    def _build_alignment_inputs(
        self,
        tokens: list[LyricToken],
        readings: list[str],
    ) -> tuple[list[str], list[str], list[int], list[dict[str, Any]]]:
        """Build (ph_seq, word_seq, ph_idx_to_word_idx, unit_meta) for HubertFA decoder.

        Decomposes each token into minimal atomic K-Stage displayGroup spans (`span_idx`):
          - single kanji run (`失`, `仰`, `月白炎`, `記憶`)
          - single kana mora (`く`, `し`, `キ`, `ラ`, `ラ`, `も`, `の`)
          - single English word (`amulet`, `in`, `days`)
        """
        ph_seq: list[str] = ["SP"]
        ph_to_w: list[int] = [-1]
        word_seq: list[str] = []
        unit_meta: list[dict[str, Any]] = []
        span_counter = 0
        pending_sokuon: str | None = None
        last_vowel_romaji: str | None = None

        for tok_idx, (tok, r_str) in enumerate(zip(tokens, readings)):
            if tok.lang == "en":
                span_idx = span_counter
                span_counter += 1
                units = self.g2p.token_to_units(tok, reading_override=None)
                for u_idx, u in enumerate(units):
                    valid_phs = [p for p in u["phonemes"] if p in self.vocab]
                    if not valid_phs:
                        continue
                    w_idx = len(word_seq)
                    word_seq.append(u["text"])
                    unit_meta.append({
                        "tok_idx": tok_idx,
                        "span_idx": span_idx,
                        "u_idx": u_idx,
                        "surface": tok.surface,
                        "kana": u["kana"],
                        "word": u["text"],
                        "lang": u["lang"],
                        "line_idx": tok.line_idx,
                        "subline_idx": tok.subline_idx,
                        "has_kanji": False,
                        "prefix_sokuon": None,
                    })
                    for p in valid_phs:
                        ph_seq.append(p)
                        ph_to_w.append(w_idx)
                    ph_seq.append("SP")
                    ph_to_w.append(-1)
                last_vowel_romaji = None
                continue

            # Japanese: split into minimal atomic spans (kanji runs & individual kana moras)
            spans = split_surface_to_minimal_spans(tok.surface, r_str)
            for s_surf, s_read in spans:
                if s_surf in ("っ", "ッ") or s_read == "っ":
                    pending_sokuon = s_surf
                    continue
                span_idx = span_counter
                span_counter += 1
                if s_read in ("ー", "〜", "～") and last_vowel_romaji:
                    pairs = [(s_surf, last_vowel_romaji)]
                else:
                    pairs = kana_to_mora_pairs(s_read)
                for u_idx, (k_tok, r_tok) in enumerate(pairs):
                    phs = self.g2p.ja_dict.get(r_tok)
                    if not phs:
                        continue
                    valid_phs = [p for p in phs if p in self.vocab]
                    if not valid_phs:
                        continue
                    if r_tok and r_tok[-1] in "aiueo":
                        last_vowel_romaji = r_tok[-1]
                    w_idx = len(word_seq)
                    word_seq.append(r_tok)
                    unit_meta.append({
                        "tok_idx": tok_idx,
                        "span_idx": span_idx,
                        "u_idx": u_idx,
                        "surface": s_surf,
                        "kana": k_tok,
                        "word": r_tok,
                        "lang": "ja",
                        "line_idx": tok.line_idx,
                        "subline_idx": tok.subline_idx,
                        "has_kanji": has_kanji(s_surf),
                        "prefix_sokuon": pending_sokuon if u_idx == 0 else None,
                    })
                    if u_idx == 0:
                        pending_sokuon = None
                    for p in valid_phs:
                        ph_seq.append(p)
                        ph_to_w.append(w_idx)
                    ph_seq.append("SP")
                    ph_to_w.append(-1)

        return ph_seq, word_seq, ph_to_w, unit_meta

    def _score_local_candidate(
        self,
        ph_frame_logits: np.ndarray,
        ph_edge_logits: np.ndarray,
        f0: int,
        f1: int,
        tok: LyricToken,
        reading: str,
    ) -> float:
        """Score a candidate reading on local frames [f0:f1] using forced-alignment log-posterior."""
        units = self.g2p.token_to_units(tok, reading_override=reading)
        ph_seq = ["SP"]
        ph_to_w = [-1]
        word_seq = []
        for u in units:
            vphs = [p for p in u["phonemes"] if p in self.vocab]
            if not vphs:
                continue
            wi = len(word_seq)
            word_seq.append(u["text"])
            for p in vphs:
                ph_seq.append(p)
                ph_to_w.append(wi)
            ph_seq.append("SP")
            ph_to_w.append(-1)
        if not word_seq or f1 <= f0 + 2:
            return -1e9

        sub_fl = ph_frame_logits[:, :, f0:f1]
        sub_el = ph_edge_logits[:, f0:f1]
        sub_len = (f1 - f0) * self.aligner.frame_sec
        try:
            words, _ = self.aligner.decoder.decode(
                ph_frame_logits=sub_fl,
                ph_edge_logits=sub_el,
                wav_length=sub_len,
                ph_seq=ph_seq,
                word_seq=word_seq,
                ph_idx_to_word_idx=ph_to_w,
            )
        except Exception:
            return -1e9

        # Compute mean log-softmax of aligned non-SP phonemes on the full vocabulary!
        logits_2d = sub_fl[0]  # [V, T_sub]
        max_l = np.max(logits_2d, axis=0, keepdims=True)
        log_probs = logits_2d - max_l - np.log(np.sum(np.exp(logits_2d - max_l), axis=0, keepdims=True))

        scores = []
        for w in words:
            if w.text in ("SP", "AP"):
                continue
            for p in w.phonemes:
                pid = self.vocab.get(p.text, 0)
                pf0 = max(0, int(round(p.start / self.aligner.frame_sec)))
                pf1 = min(log_probs.shape[1], max(pf0 + 1, int(round(p.end / self.aligner.frame_sec))))
                scores.append(log_probs[pid, pf0:pf1])
        if not scores:
            return -1e9
        all_lp = np.concatenate(scores)
        return float(np.mean(all_lp))

    def align_raw_lyrics(
        self,
        audio_path: Path,
        raw_lyrics: str,
        *,
        disambiguate: bool = True,
        disambig_margin: float = 0.25,
        loanword_margin: float = 0.65,
        ateji_mismatch_threshold: float = 0.90,
    ) -> dict[str, Any]:
        """Align raw kanji/mixed-EN lyrics to separated vocals with acoustic disambiguation & ateji detection."""
        tokens = self.g2p.tokenize_lyrics(raw_lyrics)
        if not tokens:
            return {"aligned_words": [], "tokens": [], "disambiguations": [], "ateji_warnings": []}

        readings = [t.primary_kana for t in tokens]

        # Run HuBERT ONNX ONCE on GPU
        wav, _ = librosa.load(str(audio_path), sr=self.aligner.sr, mono=True)
        wav_len = len(wav) / self.aligner.sr
        ph_frame_logits, ph_edge_logits = self.aligner._infer_logits_chunked(wav)
        T_total = ph_frame_logits.shape[2]
        frame_sec = self.aligner.frame_sec

        # Pass 1: initial forced alignment
        ph_seq, word_seq, ph_to_w, unit_meta = self._build_alignment_inputs(tokens, readings)
        words_p1, _ = self.aligner.decoder.decode(
            ph_frame_logits=ph_frame_logits,
            ph_edge_logits=ph_edge_logits,
            wav_length=wav_len,
            ph_seq=ph_seq,
            word_seq=word_seq,
            ph_idx_to_word_idx=ph_to_w,
        )

        # Group Pass-1 aligned word spans by tok_idx
        non_sp_p1 = [w for w in words_p1 if w.text not in ("SP", "AP")]
        tok_spans: dict[int, tuple[float, float]] = {}
        for w, meta in zip(non_sp_p1, unit_meta):
            ti = meta["tok_idx"]
            if ti not in tok_spans:
                tok_spans[ti] = (float(w.start), float(w.end))
            else:
                tok_spans[ti] = (min(tok_spans[ti][0], float(w.start)), max(tok_spans[ti][1], float(w.end)))

        # Step 2A: Multi-reading acoustic disambiguation (tight ±35ms window prevents stealing neighbor frames)
        disambiguations: list[dict[str, Any]] = []
        if disambiguate:
            pad_f = int(round(0.035 / frame_sec))
            for ti, tok in enumerate(tokens):
                loan_alts = LOANWORD_ALT_READINGS.get(tok.surface, [])
                if (not tok.alt_readings and not loan_alts) or tok.is_explicit_ruby or ti not in tok_spans:
                    continue
                ts, te = tok_spans[ti]
                f0 = max(0, int(round(ts / frame_sec)) - pad_f)
                f1 = min(T_total, int(round(te / frame_sec)) + pad_f)
                base_score = self._score_local_candidate(ph_frame_logits, ph_edge_logits, f0, f1, tok, readings[ti])
                best_r, best_sc = readings[ti], base_score
                for alt in tok.alt_readings:
                    sc = self._score_local_candidate(ph_frame_logits, ph_edge_logits, f0, f1, tok, alt)
                    if sc > best_sc + disambig_margin:
                        best_r, best_sc = alt, sc
                for alt in loan_alts:
                    if alt == readings[ti]:
                        continue
                    sc = self._score_local_candidate(ph_frame_logits, ph_edge_logits, f0, f1, tok, alt)
                    if sc > best_sc + loanword_margin:
                        best_r, best_sc = alt, sc
                if best_r != readings[ti]:
                    disambiguations.append({
                        "tok_idx": ti,
                        "time_sec": round(ts, 2),
                        "surface": tok.surface,
                        "from_kana": readings[ti],
                        "to_kana": best_r,
                        "score_gain": round(best_sc - base_score, 3),
                    })
                    readings[ti] = best_r

        # Pass 2: Final forced alignment with disambiguated readings (reuses GPU logits, ~20ms CPU!)
        if disambiguations:
            ph_seq, word_seq, ph_to_w, unit_meta = self._build_alignment_inputs(tokens, readings)
            words_final, _ = self.aligner.decoder.decode(
                ph_frame_logits=ph_frame_logits,
                ph_edge_logits=ph_edge_logits,
                wav_length=wav_len,
                ph_seq=ph_seq,
                word_seq=word_seq,
                ph_idx_to_word_idx=ph_to_w,
            )
        else:
            words_final = words_p1

        # Compute full-vocab log-softmax ONCE for fast acoustic posterior mismatch (ateji detection!)
        logits_2d = ph_frame_logits[0]
        max_l = np.max(logits_2d, axis=0, keepdims=True)
        log_probs = logits_2d - max_l - np.log(np.sum(np.exp(logits_2d - max_l), axis=0, keepdims=True))
        ja_max_lp = np.max(log_probs[self.ja_ids, :], axis=0)

        # Build aligned output units & compute per-kanji-token mismatch score
        non_sp_final = [w for w in words_final if w.text not in ("SP", "AP")]
        aligned_words: list[dict[str, Any]] = []
        tok_mismatches: dict[int, list[float]] = {}
        tok_final_spans: dict[int, tuple[float, float]] = {}

        for w, meta in zip(non_sp_final, unit_meta):
            phs = [{"text": p.text, "start": float(p.start), "end": float(p.end)} for p in w.phonemes]
            nuclei = [p for p in phs if p["text"] in JA_NUCLEUS_PHONEMES]
            if nuclei:
                v_start, v_end = nuclei[0]["start"], nuclei[-1]["end"]
            else:
                v_start, v_end = float(w.start), float(w.end)

            # Frame-level acoustic mismatch vs unconstrained JA argmax
            unit_mm = []
            for p in w.phonemes:
                pid = self.vocab.get(p.text, 0)
                if pid == 0:
                    continue
                pf0 = max(0, int(round(p.start / frame_sec)))
                pf1 = min(T_total, max(pf0 + 1, int(round(p.end / frame_sec))))
                diff = ja_max_lp[pf0:pf1] - log_probs[pid, pf0:pf1]
                unit_mm.extend(diff.tolist())

            ti = meta["tok_idx"]
            if unit_mm:
                tok_mismatches.setdefault(ti, []).extend(unit_mm)
            if ti not in tok_final_spans:
                tok_final_spans[ti] = (float(w.start), float(w.end))
            else:
                tok_final_spans[ti] = (min(tok_final_spans[ti][0], float(w.start)), max(tok_final_spans[ti][1], float(w.end)))

            aligned_words.append({
                "word": w.text,
                "kana": meta["kana"],
                "surface": meta["surface"],
                "tok_idx": ti,
                "span_idx": meta["span_idx"],
                "line_idx": meta["line_idx"],
                "subline_idx": meta["subline_idx"],
                "prefix_sokuon": meta.get("prefix_sokuon"),
                "lang": meta["lang"],
                "start": float(w.start),
                "end": float(w.end),
                "vowel_start": v_start,
                "vowel_end": v_end,
                "consonant_lead_ms": round((v_start - float(w.start)) * 1000.0, 1),
                "mismatch": round(float(np.mean(unit_mm)), 3) if unit_mm else 0.0,
                "phonemes": phs,
            })

        # Step 2B: Flag unknown ateji kanji tokens with high acoustic posterior mismatch!
        ateji_warnings: list[dict[str, Any]] = []
        for ti, tok in enumerate(tokens):
            if not tok.has_kanji or tok.is_explicit_ruby or ti not in tok_mismatches:
                continue
            mm = float(np.mean(tok_mismatches[ti]))
            if mm >= ateji_mismatch_threshold:
                ts, te = tok_final_spans[ti]
                f0 = max(0, int(round(ts / frame_sec)))
                f1 = min(T_total, int(round(te / frame_sec)))
                heard = decode_unconstrained_ja_kana(ph_frame_logits, self.id_to_ph, self.ja_ids, f0, f1)
                ateji_warnings.append({
                    "tok_idx": ti,
                    "time_sec": round(ts, 2),
                    "end_sec": round(te, 2),
                    "surface": tok.surface,
                    "g2p_kana": readings[ti],
                    "heard_kana": heard,
                    "mismatch": round(mm, 3),
                })
        ateji_warnings.sort(key=lambda x: -x["mismatch"])

        return {
            "aligned_words": aligned_words,
            "tokens": [
                {
                    "tok_idx": idx,
                    "surface": t.surface,
                    "kana": readings[idx],
                    "lang": t.lang,
                    "line_idx": t.line_idx,
                    "has_kanji": t.has_kanji,
                }
                for idx, t in enumerate(tokens)
            ],
            "disambiguations": disambiguations,
            "ateji_warnings": ateji_warnings,
        }
