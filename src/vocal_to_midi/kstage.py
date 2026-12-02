"""Parser and MIDI converter for K-Stage (utau.link) beatmap manifests."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AudioPlacement:
    offset_ms: int = 0
    trim_start_ms: int = 0
    trim_end_ms: int | None = None

    def chart_to_audio_ms(self, song_ms: float) -> float:
        """Convert chart/song timeline ms -> raw audio file ms (matches audioPlacement.s)."""
        return song_ms - self.offset_ms + self.trim_start_ms

    def audio_to_chart_ms(self, audio_ms: float) -> float:
        """Convert raw audio file ms -> chart/song timeline ms (matches audioPlacement.a)."""
        return audio_ms - self.trim_start_ms + self.offset_ms


def parse_audio_placement(metadata: dict[str, Any]) -> AudioPlacement:
    """For original vocal mix (`audio.mp3`), K-Stage stores `originalAudioOffsetMs` (usually 0).
    `audioOffsetMs` and `audioTrimStartMs` apply to `instrumental.mp3`, not `audio.mp3`.
    """
    def _num(val: Any) -> float:
        return float(val) if isinstance(val, (int, float)) else 0.0

    orig_offset_ms = round(_num(metadata.get("originalAudioOffsetMs")))
    return AudioPlacement(offset_ms=orig_offset_ms, trim_start_ms=0, trim_end_ms=None)


def extract_note_lyric(note: dict[str, Any]) -> tuple[str, str]:
    """Return (kind, sung_text) from a K-Stage lyricV3 note."""
    lv3 = note.get("lyricV3")
    if not isinstance(lv3, dict):
        return ("blank", "")
    kind = lv3.get("kind")
    if kind == "hold" or ("attackNoteId" in lv3 and "fragments" not in lv3):
        return ("hold", "")
    fragments = lv3.get("fragments") or []
    atoms_text: list[str] = []
    for frag in fragments:
        for atom in frag.get("atoms") or []:
            t = atom.get("text")
            if isinstance(t, str):
                atoms_text.append(t)
    return ("attack", "".join(atoms_text))


def extract_display_lyrics(map_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract display lyric groups (kanji/display text + part IDs) from lyricV3."""
    lyrics = map_json.get("lyrics") or {}
    groups = lyrics.get("displayGroups") or []
    out: list[dict[str, Any]] = []
    for g in groups:
        parts = g.get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        out.append({
            "id": g.get("id"),
            "text": text,
            "startsNewLine": bool(g.get("startsNewLine", False)),
            "parts": [
                {
                    "id": p.get("id"),
                    "text": p.get("text", ""),
                    "reading": p.get("reading", ""),
                    "ruby": p.get("ruby", ""),
                }
                for p in parts
                if isinstance(p, dict)
            ],
        })
    return out


def parse_kstage_track(item: dict[str, Any]) -> dict[str, Any]:
    """Parse a single entry from kstage_50_maps.json into a clean ground-truth record."""
    slug = str(item["slug"])
    meta_api = item.get("meta") or {}
    boot = item["bootstrap"]
    map_json = boot["map"]["mapJson"]
    md = map_json.get("metadata") or {}
    placement = parse_audio_placement(md)
    assets = {a["filename"]: a for a in boot.get("assets") or []}

    main_notes: list[dict[str, Any]] = []
    all_notes: list[dict[str, Any]] = []

    for n in map_json.get("notes") or []:
        part_id = (n.get("partId") or "main").strip() or "main"
        start_ms = float(n["startMs"])
        dur_ms = float(n["durationMs"])
        if dur_ms <= 0:
            continue
        midi = int(round(float(n["midiNote"])))
        kind, sung_text = extract_note_lyric(n)
        audio_start_ms = placement.chart_to_audio_ms(start_ms)
        audio_end_ms = placement.chart_to_audio_ms(start_ms + dur_ms)

        rec = {
            "id": n.get("id"),
            "part_id": part_id,
            "chart_start_ms": start_ms,
            "chart_end_ms": start_ms + dur_ms,
            "audio_start_ms": audio_start_ms,
            "audio_end_ms": audio_end_ms,
            "duration_ms": dur_ms,
            "midi": midi,
            "lyric_kind": kind,
            "sung_text": sung_text,
            "breath": bool(n.get("breath", False)),
            "unpitched": bool(n.get("unpitched", False)),
            "ungraded": bool(n.get("ungraded", False)),
        }
        all_notes.append(rec)
        if part_id == "main" and not rec["breath"] and not rec["unpitched"]:
            main_notes.append(rec)

    main_notes.sort(key=lambda x: (x["audio_start_ms"], x["midi"]))
    all_notes.sort(key=lambda x: (x["audio_start_ms"], x["midi"]))

    display_groups = extract_display_lyrics(map_json)
    full_display_lyrics = "".join(
        ("\n" if g["startsNewLine"] else "") + g["text"] for g in display_groups
    ).strip()
    full_sung_kana = "".join(
        n["sung_text"] for n in main_notes if n["lyric_kind"] == "attack" and n["sung_text"]
    )

    return {
        "slug": slug,
        "title": md.get("title") or meta_api.get("title") or "",
        "title_japanese": md.get("titleJapanese") or meta_api.get("titleJapanese") or "",
        "artist": md.get("artist") or meta_api.get("artist") or "",
        "language": md.get("language") or meta_api.get("language") or "ja",
        "key": md.get("key") or meta_api.get("keyDisplay") or "",
        "bpm": md.get("bpm") or meta_api.get("bpm") or 120,
        "concert_pitch_hz": md.get("concertPitchHz", 440),
        "duration_ms": boot["map"].get("durationMs"),
        "has_audio_mp3": "audio.mp3" in assets,
        "audio_mp3_url": assets["audio.mp3"]["url"] if "audio.mp3" in assets else None,
        "original_url": md.get("originalUrl"),
        "audio_placement": {
            "offset_ms": placement.offset_ms,
            "trim_start_ms": placement.trim_start_ms,
            "trim_end_ms": placement.trim_end_ms,
        },
        "tempo_map": map_json.get("tempoMap") or {},
        "main_note_count": len(main_notes),
        "full_display_lyrics": full_display_lyrics,
        "full_sung_kana": full_sung_kana,
        "display_groups": display_groups,
        "notes_main": main_notes,
        "notes_all": all_notes,
    }


def _encode_vlq(value: int) -> bytes:
    """Encode an integer as a MIDI variable-length quantity."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def write_notes_to_midi(
    notes: list[dict[str, Any]],
    out_path: Path,
    *,
    time_key_start: str = "audio_start_ms",
    time_key_end: str = "audio_end_ms",
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> None:
    """Write a list of note dicts to a standard SMF Type-0 MIDI file (zero dependencies)."""
    # Use a fixed 120 BPM (500,000 us/beat) -> 1 tick = 500000 / 480 us = 1.041667 ms
    # Even simpler: 125 BPM (480,000 us/beat) with 480 tpq => EXACTLY 1 tick = 1 ms!
    us_per_beat = 480_000
    tpq = 480

    events: list[tuple[int, int, bytes]] = []
    # Tempo meta-event at tick 0
    events.append((0, 0, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")))

    for n in notes:
        start_tick = max(0, round(float(n[time_key_start])))
        end_tick = max(start_tick + 1, round(float(n[time_key_end])))
        midi = max(0, min(127, int(n["midi"])))
        # Order note-off (priority 1) before note-on (priority 2) at the same tick
        events.append((start_tick, 2, bytes([0x90, midi, 100])))
        events.append((end_tick, 1, bytes([0x80, midi, 0])))

    events.sort(key=lambda e: (e[0], e[1]))

    track_data = bytearray()
    last_tick = 0
    for tick, _prio, payload in events:
        delta = tick - last_tick
        last_tick = tick
        track_data.extend(_encode_vlq(delta))
        track_data.extend(payload)
    # End of track
    track_data.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    track = b"MTrk" + struct.pack(">I", len(track_data)) + bytes(track_data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + track)


def build_dataset(raw_json_path: Path, out_dir: Path) -> list[dict[str, Any]]:
    raw = json.loads(raw_json_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []

    for item in raw["maps"]:
        track = parse_kstage_track(item)
        slug = track["slug"]
        track_dir = out_dir / slug
        track_dir.mkdir(parents=True, exist_ok=True)

        (track_dir / "ground_truth.json").write_text(
            json.dumps(track, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (track_dir / "lyrics_display.txt").write_text(
            track["full_display_lyrics"] + "\n", encoding="utf-8"
        )
        (track_dir / "lyrics_kana.txt").write_text(
            track["full_sung_kana"] + "\n", encoding="utf-8"
        )
        write_notes_to_midi(track["notes_main"], track_dir / "ground_truth_audio_time.mid")

        index.append({
            "slug": slug,
            "title": track["title"],
            "artist": track["artist"],
            "language": track["language"],
            "key": track["key"],
            "bpm": track["bpm"],
            "main_note_count": track["main_note_count"],
            "has_audio_mp3": track["has_audio_mp3"],
            "audio_mp3_url": track["audio_mp3_url"],
            "audio_placement": track["audio_placement"],
        })

    (out_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return index


def _short_id(prefix: str, idx: int) -> str:
    """Deterministic compact ID matching K-Stage's alphanumeric style."""
    return f"{prefix}{idx:06x}"


def export_notes_to_kstage_map(
    notes: list[dict[str, Any]],
    *,
    title: str = "Untitled",
    artist: str = "",
    language: str = "ja",
    bpm: float = 120.0,
    bpm_changes: list[dict[str, Any]] | None = None,
    key: str = "",
    phrase_gap_ms: float = 1500.0,
    max_notes_per_page: int = 24,
    audio_offset_ms: int = 0,
) -> dict[str, Any]:
    """Serialize predicted notes (+ optional aligned sung_text) to K-Stage lyricSchemaVersion=3 mapJson."""
    sorted_notes = sorted(notes, key=lambda n: float(n["audio_start_ms"]))
    placement = AudioPlacement(offset_ms=audio_offset_ms)

    # Group notes into pages:
    # - When notes carry lyric `line_idx` (from input newlines), EVERY newline starts a new K-Stage page!
    # - Inline whitespace within a line (`subline_idx` change) stays on the SAME page, starting a new
    #   displayGroup + `playerLines.starts.main` line break!
    # - When notes have no `line_idx` (instrumental / kana-only), fall back to silence-gap paging.
    has_line_meta = any(n.get("line_idx") is not None for n in sorted_notes)

    pages_notes: list[list[dict[str, Any]]] = []
    if has_line_meta:
        cur_page_line: int | None = None
        for n in sorted_notes:
            li = n.get("line_idx")
            if not pages_notes:
                pages_notes.append([n])
                cur_page_line = li
            elif li is not None and cur_page_line is not None and li != cur_page_line:
                pages_notes.append([n])
                cur_page_line = li
            else:
                pages_notes[-1].append(n)
                if li is not None:
                    cur_page_line = li
    else:
        for n in sorted_notes:
            if not pages_notes:
                pages_notes.append([n])
            else:
                prev = pages_notes[-1][-1]
                gap = float(n["audio_start_ms"]) - float(prev["audio_end_ms"])
                if gap >= phrase_gap_ms or len(pages_notes[-1]) >= max_notes_per_page:
                    pages_notes.append([n])
                else:
                    pages_notes[-1].append(n)

    kstage_notes: list[dict[str, Any]] = []
    display_groups: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    player_line_starts: list[str] = []

    note_counter = 0
    atom_counter = 0
    frag_counter = 0
    group_counter = 0
    part_counter = 0
    last_attack_id: str | None = None

    # Map each minimal atomic span (`span_idx`) to ONE minimal 1-part displayGroup `(groupId, displayPartId)`!
    # Matches modern K-Stage charts (`5360`, `5362`, `5368`, `5387`):
    #   - Every kana mora has its own 1-char displayGroup (`ゆ`, `ら`, `り`, `ヒ`, `ト`, `ツ`)
    #   - Every contiguous kanji run has its own minimal 1-part displayGroup (`夏`, `陽炎`, `月白炎`, `失`, `仰`, `見`)
    #   - Zero multi-word line-block displayGroups!
    span_to_gp: dict[int, tuple[str, str]] = {}

    def _get_or_create_atomic_dg(span_idx: int | None, display_text: str) -> tuple[str, str]:
        nonlocal group_counter, part_counter
        if span_idx is not None and span_idx in span_to_gp:
            return span_to_gp[span_idx]
        group_counter += 1
        part_counter += 1
        gid = _short_id("g", group_counter)
        pid = _short_id("t", part_counter)
        display_groups.append({
            "id": gid,
            "parts": [{"id": pid, "text": display_text}],
            "readingSource": "manual",
        })
        if span_idx is not None:
            span_to_gp[span_idx] = (gid, pid)
        return gid, pid

    for p_idx, page_notes in enumerate(pages_notes, 1):
        page_id = f"page-{p_idx}"
        page_note_ids: list[str] = []
        page_line_breaks: list[str] = []
        last_attack_id = None
        cur_subline: int | None = None

        for n_in_p, n in enumerate(page_notes):
            note_counter += 1
            nid = _short_id("n", note_counter)
            start_ms = max(0, round(placement.audio_to_chart_ms(float(n["audio_start_ms"]))))
            end_ms = max(start_ms + 20, round(placement.audio_to_chart_ms(float(n["audio_end_ms"]))))
            dur_ms = end_ms - start_ms
            midi = max(0, min(127, int(round(float(n["midi"])))))
            sung = str(n.get("sung_text") or "").strip()
            kind = n.get("lyric_kind") or ("attack" if sung else "hold")
            n_sub = n.get("subline_idx")

            # Line break check: page start (after page 1) OR inline whitespace subline change!
            is_subline_break = (
                has_line_meta
                and n_sub is not None
                and cur_subline is not None
                and n_sub != cur_subline
            )
            if (n_in_p == 0 and p_idx > 1) or is_subline_break:
                player_line_starts.append(nid)
                page_line_breaks.append(nid)
            if n_sub is not None:
                cur_subline = n_sub

            rec: dict[str, Any] = {
                "id": nid,
                "partId": "main",
                "startMs": start_ms,
                "durationMs": dur_ms,
                "midiNote": midi,
                "pageId": page_id,
                "type": "Normal",
            }

            atoms_meta = n.get("atoms_meta")
            if sung and kind != "hold":
                if atoms_meta and isinstance(atoms_meta, list):
                    # Emit one fragment per minimal atomic displayGroup (identical to modern K-Stage charts!)
                    frags_by_group: list[tuple[str, list[dict[str, Any]]]] = []
                    for am in atoms_meta:
                        a_kana = str(am.get("kana") or "").strip()
                        if not a_kana:
                            continue
                        # Emit preceding sokuon (`っ`/`ッ`) as its own minimal 1-char displayGroup fragment!
                        sokuon = am.get("prefix_sokuon")
                        if sokuon:
                            s_gid, s_pid = _get_or_create_atomic_dg(None, str(sokuon))
                            atom_counter += 1
                            s_atom = {"id": _short_id("a", atom_counter), "text": "っ", "displayPartId": s_pid}
                            frags_by_group.append((s_gid, [s_atom]))

                        s_idx = am.get("span_idx", am.get("tok_idx"))
                        disp_surf = str(am.get("surface") or a_kana).strip()
                        # Don't emit furigana ruby like \alt{は}{わ} / \alt{へ}{え} / \alt{を}{お} for standard particles!
                        if disp_surf in ("は", "へ", "を") and a_kana in ("わ", "え", "お"):
                            a_kana = disp_surf
                        gid, pid = _get_or_create_atomic_dg(s_idx, disp_surf)
                        atom_counter += 1
                        atom_obj = {"id": _short_id("a", atom_counter), "text": a_kana, "displayPartId": pid}
                        if frags_by_group and frags_by_group[-1][0] == gid:
                            frags_by_group[-1][1].append(atom_obj)
                        else:
                            frags_by_group.append((gid, [atom_obj]))

                    fragments = []
                    for gid, atom_objs in frags_by_group:
                        frag_counter += 1
                        fragments.append({"id": _short_id("f", frag_counter), "groupId": gid, "atoms": atom_objs})
                    if fragments:
                        rec["lyricV3"] = {"kind": "attack", "fragments": fragments}
                        last_attack_id = nid
                else:
                    s_idx = n.get("span_idx", n.get("tok_idx"))
                    disp_surf = str(n.get("display_surface") or sung).strip()
                    gid, pid = _get_or_create_atomic_dg(s_idx, disp_surf)
                    frag_counter += 1
                    atom_counter += 1
                    rec["lyricV3"] = {
                        "kind": "attack",
                        "fragments": [
                            {
                                "id": _short_id("f", frag_counter),
                                "groupId": gid,
                                "atoms": [{"id": _short_id("a", atom_counter), "text": sung, "displayPartId": pid}],
                            }
                        ],
                    }
                    last_attack_id = nid
            elif last_attack_id is not None:
                rec["lyricV3"] = {"kind": "hold", "attackNoteId": last_attack_id}

            kstage_notes.append(rec)
            page_note_ids.append(nid)

        p_start = kstage_notes[-len(page_notes)]["startMs"]
        p_end = kstage_notes[-1]["startMs"] + kstage_notes[-1]["durationMs"]
        pages.append({
            "id": page_id,
            "startMs": p_start,
            "endMs": p_end,
            "noteIds": page_note_ids,
            "lineBreakNoteIds": page_line_breaks,
            "lineBreakNoteId": page_line_breaks[0] if page_line_breaks else None,
        })

    first_ms = kstage_notes[0]["startMs"] if kstage_notes else 0
    tm_changes = bpm_changes if bpm_changes else [{"startMs": first_ms, "bpm": bpm}]
    ts_start = int(tm_changes[0]["startMs"])
    return {
        "lyricSchemaVersion": 3,
        "gameplayScreenVersion": 2,
        "metadata": {
            "title": title,
            "artist": artist,
            "language": language,
            "bpm": float(tm_changes[0]["bpm"]),
            "key": key,
            "concertPitchHz": 440,
            "originalAudioOffsetMs": audio_offset_ms,
            "audioFile": "audio.mp3",
            "mediaFile": "audio.mp3",
        },
        "tempoMap": {
            "bpmChanges": tm_changes,
            "timeSignatures": [{"startMs": ts_start, "numerator": 4, "denominator": 4}],
        },
        "notes": kstage_notes,
        "pages": pages,
        "sections": [{"id": _short_id("s", 1), "startMs": first_ms, "kind": "intro", "name": ""}],
        "lyrics": {"displayGroups": display_groups},
        "playerLines": {"version": 1, "starts": {"main": player_line_starts}},
        "vocalParts": [{"id": "main", "name": "Main", "color": "#ff355e"}],
    }


def export_notes_to_kstage_backup(
    notes: list[dict[str, Any]],
    out_path: Path,
    *,
    slug: str = "draft",
    title: str = "Untitled",
    artist: str = "",
    language: str = "ja",
    bpm: float = 120.0,
    bpm_changes: list[dict[str, Any]] | None = None,
    key: str = "",
) -> dict[str, Any]:
    """Write a K-Stage `kstage-editor-recovery` backup JSON ready for editor import."""
    from datetime import datetime, timezone

    map_json = export_notes_to_kstage_map(
        notes, title=title, artist=artist, language=language, bpm=bpm, bpm_changes=bpm_changes, key=key
    )
    payload = {
        "format": "kstage-editor-recovery",
        "schemaVersion": 1,
        "exportedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "slug": slug,
        "mapJson": map_json,
        "lyricsDraft": None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    idx = build_dataset(root / "data/raw/kstage_50_maps.json", root / "data/processed")
    with_audio = [x for x in idx if x["has_audio_mp3"]]
    print(f"Built {len(idx)} tracks ({len(with_audio)} with audio.mp3, {sum(x['main_note_count'] for x in with_audio)} main notes).")
