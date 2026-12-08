"""Assemble the Qwen narration and staged HKUST(GZ) frames into one video.

Expected inputs under ``tmp/video-hkustgz``:
  storyboard.json, qwen-00.wav ... qwen-08.wav,
  scene-00-0.png ... scene-08-2.png.

Usage:
  python scripts/assemble_hkust_video.py
  python scripts/assemble_hkust_video.py --no-asr  # sentence-timing fallback

The final movie is encoded once from a PCM narration master. This avoids
concatenating AAC clips, whose encoder delay can produce boundary timestamp
errors. The fallback subtitle timing is explicitly recorded in subtitle_qa.json.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import wave
from pathlib import Path
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tmp" / "video-hkustgz"
OUT = ROOT / "output" / "video-hkustgz"
STORYBOARD = WORK / "storyboard.json"
TARGET = OUT / "project4-XingjianLIXiangnanGAO.mp4"
ASR_DEPS = ROOT / "tmp" / "asr-deps"
ASR_CACHE = ROOT / "tmp" / "asr-models" / "models--Systran--faster-whisper-tiny.en"

WIDTH = 1920
HEIGHT = 1080
FPS = 30
TARGET_SECONDS = 240
TARGET_FRAMES = FPS * TARGET_SECONDS
SAMPLE_RATE = 48_000
SAMPLE_WIDTH = 2
CHANNELS = 1
INTER_SCENE_PAUSE = 0.22
MAX_TEMPO = 1.10

# ASS colors use &HAABBGGRR order. The white caption box sits below the slide
# body (ends at y=936) and above the template's horizontal line (y=1066).
SUBTITLE_STYLE = (
    "Style: Caption,Arial,38,&H00663300,&H00663300,&H00FFFFFF,&H00FFFFFF,"
    "0,0,0,0,100,100,0,0,3,8,0,2,112,112,42,1"
)


def find_program(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    suffix = ".exe" if os.name == "nt" else ""
    candidates = [
        ROOT / "tmp" / "video-deps" / "bin" / f"{name}{suffix}",
        ROOT / "tmp" / "asr-deps" / "bin" / f"{name}{suffix}",
        ROOT / "tmp" / "video-deps" / f"{name}{suffix}",
        ROOT / "tmp" / "asr-deps" / f"{name}{suffix}",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"Could not find {name}; install FFmpeg or add it to PATH."
    )


def run(command: list[str], *, cwd: Path | None = None) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.stdout.strip()


def ffprobe_json(ffprobe: str, path: Path) -> dict[str, Any]:
    output = run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(output)


def media_duration(ffprobe: str, path: Path) -> float:
    data = ffprobe_json(ffprobe, path)
    return float(data["format"]["duration"])


def read_storyboard() -> dict[str, Any]:
    if not STORYBOARD.is_file():
        raise FileNotFoundError(f"Missing storyboard: {STORYBOARD}")
    story = json.loads(STORYBOARD.read_text(encoding="utf-8"))
    scenes = story.get("scenes")
    if not isinstance(scenes, list) or len(scenes) != 9:
        raise ValueError("storyboard.json must contain exactly nine scenes")
    if sum(int(scene.get("duration", 0)) for scene in scenes) != TARGET_SECONDS:
        raise ValueError("Storyboard scene durations must sum to 240 seconds")
    for index, scene in enumerate(scenes):
        if not scene.get("narration", "").strip():
            raise ValueError(f"Scene {index:02d} has no narration")
    return story


def validate_inputs(story: dict[str, Any]) -> tuple[list[Path], list[list[Path]]]:
    voices: list[Path] = []
    frames: list[list[Path]] = []
    missing: list[str] = []
    for index in range(9):
        voice = WORK / f"qwen-{index:02d}.wav"
        if not voice.is_file() or voice.stat().st_size < 2048:
            missing.append(str(voice))
        voices.append(voice)

        scene_frames = []
        for phase in range(3):
            image_path = WORK / f"scene-{index:02d}-{phase}.png"
            if not image_path.is_file():
                missing.append(str(image_path))
            else:
                with Image.open(image_path) as image:
                    if image.size != (WIDTH, HEIGHT):
                        raise ValueError(
                            f"Expected {WIDTH}x{HEIGHT} image, got {image.size}: {image_path}"
                        )
                    image.verify()
            scene_frames.append(image_path)
        frames.append(scene_frames)
    if missing:
        listing = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"Required inputs are not ready:\n{listing}")
    return voices, frames


def get_model_path() -> Path | None:
    override = os.environ.get("FASTER_WHISPER_MODEL_PATH")
    if override:
        path = Path(override)
        if path.exists():
            return path
    snapshots = ASR_CACHE / "snapshots"
    if snapshots.is_dir():
        candidates = sorted(
            (p for p in snapshots.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for candidate in candidates:
            if (candidate / "model.bin").is_file():
                return candidate
    return None


def recognize_words(audio: Path, model: Any) -> list[dict[str, Any]]:
    segments, _info = model.transcribe(
        str(audio),
        language="en",
        beam_size=3,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    words: list[dict[str, Any]] = []
    for segment in segments:
        for item in segment.words or []:
            if item.start is None or item.end is None or not item.word.strip():
                continue
            words.append(
                {
                    "start": float(item.start),
                    "end": float(item.end),
                    "text": item.word,
                }
            )
    return words


def read_asr_cache(voice: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Reuse the companion review-ASR JSON when it matches this WAV."""
    cache = voice.with_suffix(".asr.json")
    if not cache.is_file() or cache.stat().st_mtime < voice.stat().st_mtime:
        return None, None
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        words = []
        for segment in data:
            for item in segment.get("words", []):
                if item.get("start") is None or item.get("end") is None:
                    continue
                text = str(item.get("word", "")).strip()
                if text:
                    words.append(
                        {
                            "start": float(item["start"]),
                            "end": float(item["end"]),
                            "text": text,
                        }
                    )
        return (words, str(cache)) if words else (None, "ASR cache had no word timestamps")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return None, f"Could not read ASR cache: {type(exc).__name__}: {exc}"


def norm_chars(value: str) -> str:
    return "".join(re.findall(r"[a-z0-9]", value.lower()))


def map_script_word_times(
    script: str, asr_words: list[dict[str, Any]], audio_seconds: float
) -> tuple[list[dict[str, Any]], float]:
    """Align known script words to ASR word timestamps at character level.

    Character alignment handles TTS spellings such as "V G G T" versus an
    ASR transcription of "VGGT" while retaining the wording from the script.
    Unmatched script characters are interpolated between neighboring matches.
    """
    tokens = script.split()
    if not tokens:
        return [], 0.0
    script_chars: list[str] = []
    owners: list[int] = []
    for index, token in enumerate(tokens):
        chars = norm_chars(token)
        script_chars.extend(chars)
        owners.extend([index] * len(chars))

    asr_chars: list[str] = []
    asr_times: list[tuple[float, float]] = []
    for word in asr_words:
        chars = norm_chars(word["text"])
        start = max(0.0, min(audio_seconds, float(word["start"])))
        end = max(start, min(audio_seconds, float(word["end"])))
        for char in chars:
            asr_chars.append(char)
            asr_times.append((start, end))

    if not asr_chars or not script_chars:
        return uniform_word_times(script, audio_seconds), 0.0

    mapped: list[tuple[float, float] | None] = [None] * len(script_chars)
    matcher = difflib.SequenceMatcher(
        a=script_chars, b=asr_chars, autojunk=False
    )
    matching_chars = 0
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapped[block.a + offset] = asr_times[block.b + offset]
            matching_chars += 1

    known = [i for i, value in enumerate(mapped) if value is not None]
    if not known:
        return uniform_word_times(script, audio_seconds), 0.0

    # Fill any words not recognized by Whisper using the nearest aligned time
    # interval. This keeps exact script spelling while avoiding invented ASR text.
    for index, value in enumerate(mapped):
        if value is not None:
            continue
        left = next((j for j in range(index - 1, -1, -1) if mapped[j] is not None), None)
        right = next((j for j in range(index + 1, len(mapped)) if mapped[j] is not None), None)
        if left is None and right is not None:
            right_start = mapped[right][0]  # type: ignore[index]
            width = min(0.35, right_start / (right + 1))
            start = max(0.0, right_start - width * (right + 1 - index))
            mapped[index] = (start, min(right_start, start + width))
        elif right is None and left is not None:
            left_end = mapped[left][1]  # type: ignore[index]
            width = min(0.35, max(0.0, audio_seconds - left_end) / (len(mapped) - left))
            start = min(audio_seconds, left_end + width * (index - left - 1))
            mapped[index] = (start, min(audio_seconds, start + width))
        elif left is not None and right is not None:
            left_end = mapped[left][1]  # type: ignore[index]
            right_start = mapped[right][0]  # type: ignore[index]
            room = max(0.0, right_start - left_end)
            count = right - left - 1
            slot = room / max(1, count)
            start = left_end + slot * (index - left - 1)
            mapped[index] = (start, min(right_start, start + slot))

    by_token: list[list[tuple[float, float]]] = [[] for _ in tokens]
    for owner, timing in zip(owners, mapped):
        if timing is not None:
            by_token[owner].append(timing)

    token_times: list[dict[str, Any]] = []
    mean_duration = audio_seconds / max(1, len(tokens))
    last_end = 0.0
    for index, token in enumerate(tokens):
        values = by_token[index]
        if values:
            start = min(t[0] for t in values)
            end = max(t[1] for t in values)
        else:
            start = last_end
            end = min(audio_seconds, start + mean_duration)
        start = max(last_end, min(max(0.0, audio_seconds - 0.04), start))
        end = max(start + 0.04, min(audio_seconds, end))
        end = min(audio_seconds, end)
        token_times.append({"text": token, "start": start, "end": end})
        last_end = end

    alignment_ratio = matching_chars / max(1, len(script_chars))
    return token_times, alignment_ratio


def uniform_word_times(script: str, audio_seconds: float) -> list[dict[str, Any]]:
    """Fallback: distribute each sentence by its word count over speech time."""
    tokens = script.split()
    if not tokens:
        return []
    sentences: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        current.append(token)
        if re.search(r"[.!?][\"')\]]*$", token):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    total_words = sum(map(len, sentences))
    cursor = 0.0
    result = []
    for sentence in sentences:
        duration = audio_seconds * len(sentence) / max(1, total_words)
        per_word = duration / max(1, len(sentence))
        for token in sentence:
            result.append({"text": token, "start": cursor, "end": cursor + per_word})
            cursor += per_word
    if result:
        result[-1]["end"] = audio_seconds
    return result


def make_captions(
    token_times: list[dict[str, Any]],
    scene_start: float,
    scene_duration: float,
    tempo: float,
    *,
    max_chars: int = 90,
    max_words: int = 18,
) -> list[dict[str, Any]]:
    """Group script-correct word timestamps into readable subtitle cues."""
    prepared = []
    for item in token_times:
        start = scene_start + float(item["start"]) / tempo
        end = scene_start + float(item["end"]) / tempo
        prepared.append(
            {
                "text": item["text"],
                "start": max(scene_start, start - 0.025),
                "end": min(scene_start + scene_duration, end + 0.10),
            }
        )
    cues: list[dict[str, Any]] = []
    group: list[dict[str, Any]] = []

    def emit() -> None:
        nonlocal group
        if not group:
            return
        text = " ".join(item["text"] for item in group)
        start = group[0]["start"]
        end = max(item["end"] for item in group)
        cues.append({"start": start, "end": end, "text": text})
        group = []

    for item in prepared:
        candidate = group + [item]
        candidate_text = " ".join(word["text"] for word in candidate)
        sentence_end = bool(re.search(r"[.!?][\"')\]]*$", item["text"]))
        too_long = len(candidate_text) > max_chars or len(candidate) > max_words
        too_slow = bool(group) and item["end"] - group[0]["start"] > 6.0
        if group and (too_long or too_slow):
            emit()
        group.append(item)
        clause_end = bool(re.search(r"[,;:][\"')\]]*$", item["text"]))
        group_length = len(" ".join(word["text"] for word in group))
        if sentence_end or (clause_end and group_length >= 58):
            emit()
    emit()

    # Short pronunciation fragments flash on screen. Merge them with an
    # adjacent cue in this scene, allowing up to about 110 characters.
    merged: list[dict[str, Any]] = []
    index = 0
    while index < len(cues):
        cue = cues[index]
        short = cue["end"] - cue["start"] < 1.2

        def mergeable(left: dict[str, Any], right: dict[str, Any]) -> bool:
            combined = len(left["text"]) + len(right["text"]) + 1
            span = right["end"] - left["start"]
            gap = right["start"] - left["end"]
            return combined <= 110 and span <= 7.0 and gap <= 0.65

        if short and merged and mergeable(merged[-1], cue):
            merged[-1]["end"] = cue["end"]
            merged[-1]["text"] += " " + cue["text"]
            index += 1
            continue
        if short and index + 1 < len(cues) and mergeable(cue, cues[index + 1]):
            next_cue = cues[index + 1]
            merged.append(
                {
                    "start": cue["start"],
                    "end": next_cue["end"],
                    "text": cue["text"] + " " + next_cue["text"],
                }
            )
            index += 2
            continue
        merged.append(cue)
        index += 1
    return merged


def wrap_subtitle(text: str, width: int = 65) -> str:
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
    if not lines:
        return ""
    if len(lines) <= 2:
        return "\\N".join(lines)
    # This should be rare due to the cue length limit. Keep captions readable.
    return "\\N".join([lines[0], " ".join(lines[1:])])


def ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, centiseconds = divmod(centiseconds, 360_000)
    minutes, centiseconds = divmod(centiseconds, 6_000)
    sec, centiseconds = divmod(centiseconds, 100)
    return f"{hours}:{minutes:02d}:{sec:02d}.{centiseconds:02d}"


def srt_time(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    sec, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{sec:02d},{milliseconds:03d}"


def allocate_frames(weights: list[float]) -> list[int]:
    exact = [weight / sum(weights) * TARGET_FRAMES for weight in weights]
    counts = [int(math.floor(value)) for value in exact]
    remaining = TARGET_FRAMES - sum(counts)
    order = sorted(range(len(weights)), key=lambda i: exact[i] - counts[i], reverse=True)
    for index in order[:remaining]:
        counts[index] += 1
    if sum(counts) != TARGET_FRAMES:
        raise AssertionError("Frame allocation did not produce exactly 240 seconds")
    return counts


def write_silence(wav: wave.Wave_write, frames: int) -> None:
    if frames <= 0:
        return
    silence = b"\x00" * min(frames, SAMPLE_RATE) * SAMPLE_WIDTH
    chunk_frames = len(silence) // SAMPLE_WIDTH
    remaining = frames
    while remaining:
        take = min(remaining, chunk_frames)
        wav.writeframesraw(silence[: take * SAMPLE_WIDTH])
        remaining -= take


def escape_concat_path(path: Path) -> str:
    value = path.as_posix()
    return value.replace("'", "'\\''")


def write_manifests(
    frames: list[list[Path]], frame_counts: list[int], captions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    manifest_lines = ["ffconcat version 1.0"]
    for scene_index, scene_frames in enumerate(frames):
        scene_frames_count = frame_counts[scene_index]
        base, remainder = divmod(scene_frames_count, len(scene_frames))
        for phase, image_path in enumerate(scene_frames):
            phase_frames = base + (1 if phase < remainder else 0)
            manifest_lines.append(f"file '{escape_concat_path(image_path)}'")
            manifest_lines.append(f"duration {phase_frames / FPS:.9f}")
    # Repeating the last file makes concat honor its final duration.
    manifest_lines.append(f"file '{escape_concat_path(frames[-1][-1])}'")
    (WORK / "video_frames.ffconcat").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    ass = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {WIDTH}",
        f"PlayResY: {HEIGHT}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        SUBTITLE_STYLE,
        "[Events]",
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    srt_blocks = []
    qa_cues = []
    previous_end = -1.0
    for number, cue in enumerate(captions, 1):
        start = float(cue["start"])
        end = float(cue["end"])
        if end <= start:
            raise ValueError(f"Invalid subtitle cue {number}: {cue}")
        if start + 1e-4 < previous_end:
            raise ValueError(f"Subtitle cues overlap at cue {number}")
        previous_end = end
        visible = wrap_subtitle(str(cue["text"]))
        ass_text = visible.replace("{", r"\{").replace("}", r"\}")
        srt_text = visible.replace(r"\N", "\n")
        ass.append(
            f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Caption,,0,0,0,,{ass_text}"
        )
        srt_blocks.append(
            f"{number}\n{srt_time(start)} --> {srt_time(end)}\n{srt_text}"
        )
        qa_cues.append({"index": number, "start": start, "end": end, "text": cue["text"]})

    (WORK / "captions.ass").write_text("\n".join(ass) + "\n", encoding="utf-8")
    (OUT / "project4-English.srt").write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")
    (OUT / "project4-English.ass").write_text("\n".join(ass) + "\n", encoding="utf-8")
    return qa_cues


def load_asr_model(model_path: Path) -> Any:
    if not ASR_DEPS.is_dir():
        raise FileNotFoundError(f"Missing local faster-whisper dependencies: {ASR_DEPS}")
    sys.path.insert(0, str(ASR_DEPS))
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    return WhisperModel(str(model_path), device="cpu", compute_type="int8")


def build(args: argparse.Namespace) -> None:
    ffmpeg = find_program("ffmpeg")
    ffprobe = find_program("ffprobe")
    story = read_storyboard()
    voices, frames = validate_inputs(story)
    OUT.mkdir(parents=True, exist_ok=True)
    pcm_dir = WORK / "pcm"
    pcm_dir.mkdir(parents=True, exist_ok=True)

    asr_model = None
    asr_mode = "sentence_word_count_fallback"
    fallback_reason = None
    model_path = None
    cached_results: list[tuple[list[dict[str, Any]] | None, str | None]] = [
        read_asr_cache(voice) for voice in voices
    ] if not args.no_asr else [(None, None)] * len(voices)
    if not args.no_asr:
        needs_live_asr = any(words is None for words, _cache_path in cached_results)
        model_path = get_model_path() if needs_live_asr else None
        if model_path is not None:
            try:
                asr_model = load_asr_model(model_path)
                asr_mode = "faster_whisper_tiny.en_word_timestamps_script_corrected"
            except Exception as exc:  # keep a usable deterministic fallback
                fallback_reason = f"ASR model unavailable: {type(exc).__name__}: {exc}"
        elif needs_live_asr:
            fallback_reason = "Local faster-whisper tiny.en model was not found"
        else:
            asr_mode = "cached_faster_whisper_tiny.en_word_timestamps_script_corrected"
    else:
        fallback_reason = "--no-asr was requested"

    source_durations: list[float] = []
    normalized_wavs: list[Path] = []
    asr_by_scene: list[list[dict[str, Any]]] = []
    asr_errors: list[str | None] = []

    for index, voice in enumerate(voices):
        normalized = pcm_dir / f"qwen-{index:02d}-48k-mono.wav"
        run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(voice),
                "-vn",
                "-ac",
                str(CHANNELS),
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(normalized),
            ]
        )
        duration = media_duration(ffprobe, normalized)
        if duration < 1.0:
            raise ValueError(f"Voice clip is unexpectedly short ({duration:.2f}s): {voice}")
        source_durations.append(duration)
        normalized_wavs.append(normalized)

        words, cache_source = cached_results[index]
        error = None
        if words is not None:
            print(f"ASR CACHE {index:02d}: {cache_source}", flush=True)
        else:
            words = []
        if not words and asr_model is not None:
            try:
                words = recognize_words(normalized, asr_model)
                if not words:
                    error = "Whisper returned no word timestamps"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        elif not words and fallback_reason:
            error = fallback_reason
        elif not words and cache_source:
            error = cache_source
        asr_by_scene.append(words)
        asr_errors.append(error)
        print(f"VOICE {index:02d}: {duration:.2f}s; ASR words={len(words)}", flush=True)

    base_pauses_total = INTER_SCENE_PAUSE * (len(voices) - 1)
    speech_budget = TARGET_SECONDS - base_pauses_total
    raw_total = sum(source_durations)
    # Keep short narration at its natural speed and distribute the remaining
    # time as quiet slide holds. Only speed up when speech would otherwise run
    # past the four-minute target; never slow short speech unnaturally.
    tempo = max(1.0, raw_total / speech_budget)
    if tempo > MAX_TEMPO:
        raise ValueError(
            f"Qwen speech needs tempo {tempo:.3f} to reach {TARGET_SECONDS}s "
            f"with short pauses; maximum gentle speedup is {MAX_TEMPO:.2f}. "
            "Revise narration or regenerate audio instead of aggressive time stretch."
        )

    stretched_wavs: list[Path] = []
    stretched_durations: list[float] = []
    for index, source in enumerate(normalized_wavs):
        stretched = pcm_dir / f"qwen-{index:02d}-tempo.wav"
        run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-af",
                f"atempo={tempo:.8f}",
                "-ac",
                str(CHANNELS),
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(stretched),
            ]
        )
        duration = media_duration(ffprobe, stretched)
        stretched_wavs.append(stretched)
        stretched_durations.append(duration)

    actual_speech_total = sum(stretched_durations)
    pause_total = TARGET_SECONDS - actual_speech_total
    if pause_total + 0.005 < base_pauses_total:
        raise ValueError(
            "Encoded speech leaves too little room for the required short scene pauses; "
            "increase the allowed mild speedup or revise narration."
        )
    extra_hold_total = max(0.0, pause_total - base_pauses_total)
    speech_weight_total = sum(stretched_durations)
    scene_pauses = [
        (INTER_SCENE_PAUSE if index < len(voices) - 1 else 0.0)
        + extra_hold_total * duration / max(1e-9, speech_weight_total)
        for index, duration in enumerate(stretched_durations)
    ]
    ideal_weights = [duration + pause for duration, pause in zip(stretched_durations, scene_pauses)]
    scene_frames = allocate_frames(ideal_weights)
    scene_durations = [frames_count / FPS for frames_count in scene_frames]
    scene_starts: list[float] = []
    cursor = 0.0
    for duration in scene_durations:
        scene_starts.append(cursor)
        cursor += duration
    assert round(cursor * FPS) == TARGET_FRAMES

    # Build a single PCM file with per-scene tail gaps. The later MP4 step is
    # the only lossy audio encoding in the pipeline.
    master_wav = OUT / "narration-master.wav"
    with wave.open(str(master_wav), "wb") as master:
        master.setnchannels(CHANNELS)
        master.setsampwidth(SAMPLE_WIDTH)
        master.setframerate(SAMPLE_RATE)
        for index, stretched in enumerate(stretched_wavs):
            with wave.open(str(stretched), "rb") as source:
                if (
                    source.getnchannels() != CHANNELS
                    or source.getsampwidth() != SAMPLE_WIDTH
                    or source.getframerate() != SAMPLE_RATE
                ):
                    raise ValueError(f"Unexpected PCM format: {stretched}")
                speech_frames = source.getnframes()
                scene_audio_frames = scene_frames[index] * SAMPLE_RATE // FPS
                silence_frames = scene_audio_frames - speech_frames
                if silence_frames < 0:
                    raise ValueError(
                        f"Scene {index:02d} voice exceeds its allocated picture time by "
                        f"{-silence_frames / SAMPLE_RATE:.3f}s"
                    )
                master.writeframesraw(source.readframes(speech_frames))
                write_silence(master, silence_frames)

    master_seconds = media_duration(ffprobe, master_wav)
    if abs(master_seconds - TARGET_SECONDS) > 0.005:
        raise ValueError(f"PCM master is {master_seconds:.4f}s, expected exactly 240s")

    all_captions: list[dict[str, Any]] = []
    word_records: list[dict[str, Any]] = []
    scene_qa: list[dict[str, Any]] = []
    for index, scene in enumerate(story["scenes"]):
        raw_duration = source_durations[index]
        stretched_duration = stretched_durations[index]
        effective_tempo = raw_duration / stretched_duration
        words = asr_by_scene[index]
        local_error = asr_errors[index]
        if words:
            token_times, alignment_ratio = map_script_word_times(
                scene["narration"], words, raw_duration
            )
            if alignment_ratio < 0.55:
                # Weak recognition is less useful than transparent sentence timing.
                token_times = uniform_word_times(scene["narration"], raw_duration)
                local_error = f"Low script/ASR character alignment ({alignment_ratio:.2f})"
                alignment_ratio = 0.0
                timing_mode = "sentence_word_count_fallback"
            else:
                timing_mode = "word_timestamps_script_corrected"
        else:
            token_times = uniform_word_times(scene["narration"], raw_duration)
            alignment_ratio = 0.0
            timing_mode = "sentence_word_count_fallback"
        cues = make_captions(
            token_times,
            scene_starts[index],
            scene_durations[index],
            effective_tempo,
        )
        all_captions.extend(cues)
        for word in words:
            word_records.append(
                {
                    "scene": index,
                    "start": scene_starts[index] + float(word["start"]) / effective_tempo,
                    "end": scene_starts[index] + float(word["end"]) / effective_tempo,
                    "asr_text": word["text"],
                }
            )
        actual_pause = scene_durations[index] - stretched_duration
        if actual_pause < -0.001:
            raise ValueError(f"Scene {index:02d} has a negative pause")
        scene_qa.append(
            {
                "id": scene.get("id", f"scene-{index:02d}"),
                "source_voice_seconds": round(raw_duration, 4),
                "allocated_picture_seconds": round(scene_durations[index], 4),
                "effective_tempo": round(effective_tempo, 5),
                "pause_after_speech_seconds": round(actual_pause, 4),
                "planned_pause_seconds": round(scene_pauses[index], 4),
                "asr_word_count": len(words),
                "asr_alignment_ratio": round(alignment_ratio, 4),
                "subtitle_timing": timing_mode,
                "fallback_reason": local_error,
                "subtitle_count": len(cues),
            }
        )

    # Keep subtitle timings ordered and non-overlapping after centisecond rounding.
    for index in range(1, len(all_captions)):
        if all_captions[index]["start"] < all_captions[index - 1]["end"]:
            all_captions[index]["start"] = all_captions[index - 1]["end"] + 0.02
    for cue in all_captions:
        cue["start"] = max(0.0, cue["start"])
        cue["end"] = min(TARGET_SECONDS, cue["end"])
        if cue["end"] <= cue["start"]:
            raise ValueError(f"Subtitle cue collapsed after timing correction: {cue}")

    caption_qa = write_manifests(frames, scene_frames, all_captions)
    (OUT / "asr-word-timestamps.json").write_text(
        json.dumps(word_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "narration-English.txt").write_text(
        "\n\n".join(
            f"{index + 1}. {scene.get('title', scene.get('id', 'Scene'))}\n{scene['narration']}"
            for index, scene in enumerate(story["scenes"])
        )
        + "\n",
        encoding="utf-8",
    )

    concat_probe = OUT / "assembly-inputs.json"
    concat_probe.write_text(
        json.dumps(
            {
                "source_voices": [str(path.relative_to(ROOT)) for path in voices],
                "source_frames": [[str(path.relative_to(ROOT)) for path in row] for row in frames],
                "source_voice_seconds": source_durations,
                "global_tempo": tempo,
                "scene_frame_counts": scene_frames,
                "scene_seconds": scene_durations,
                "pcm_master_seconds": master_seconds,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    ffmpeg_filter = "fps=30,ass=captions.ass,format=yuv420p"
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            "video_frames.ffconcat",
            "-i",
            str(master_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            ffmpeg_filter,
            "-r",
            str(FPS),
            "-fps_mode",
            "cfr",
            "-frames:v",
            str(TARGET_FRAMES),
            "-t",
            str(TARGET_SECONDS),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=9",
            "-movflags",
            "+faststart",
            str(TARGET),
        ],
        cwd=WORK,
    )

    video_probe = ffprobe_json(ffprobe, TARGET)
    video_stream = next(stream for stream in video_probe["streams"] if stream["codec_type"] == "video")
    audio_stream = next(stream for stream in video_probe["streams"] if stream["codec_type"] == "audio")
    final_seconds = float(video_probe["format"]["duration"])
    final_frames = int(video_stream.get("nb_frames") or TARGET_FRAMES)
    checks = {
        "target_duration_seconds": TARGET_SECONDS,
        "actual_duration_seconds": round(final_seconds, 4),
        "video_codec": video_stream.get("codec_name"),
        "audio_codec": audio_stream.get("codec_name"),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "frame_rate": video_stream.get("r_frame_rate"),
        "frame_count": final_frames,
        "pix_fmt": video_stream.get("pix_fmt"),
        "audio_sample_rate": audio_stream.get("sample_rate"),
            "global_tempo": round(tempo, 6),
            "pause_policy": "natural-speed narration; remaining time distributed as scene holds",
        "audio_encoding_passes": 1,
    }
    if (
        abs(final_seconds - TARGET_SECONDS) > 0.06
        or checks["video_codec"] != "h264"
        or checks["audio_codec"] != "aac"
        or checks["width"] != WIDTH
        or checks["height"] != HEIGHT
        or checks["frame_rate"] != "30/1"
        or final_frames != TARGET_FRAMES
        or checks["pix_fmt"] != "yuv420p"
    ):
        raise RuntimeError(f"Rendered video failed media QA: {checks}")

    subtitle_qa = {
        "method": asr_mode if all(s["subtitle_timing"] == "word_timestamps_script_corrected" for s in scene_qa) else "mixed_or_sentence_fallback",
        "asr_model": str(model_path) if model_path and asr_model is not None else None,
        "fallback_note": (
            "Fallback cue times are distributed by sentence word count across each scene's speech duration; "
            "they are approximate and were not produced by word-level recognition."
            if any(s["subtitle_timing"] == "sentence_word_count_fallback" for s in scene_qa)
            else None
        ),
        "style": {
            "font": "Arial",
            "text_color": "#003366",
            "box_color": "#FFFFFF",
            "bottom_margin_pixels": 58,
            "template_rule_y": 1066,
            "content_bottom_y": 936,
        },
        "cue_count": len(caption_qa),
        "non_overlapping": True,
        "cues": caption_qa,
        "scenes": scene_qa,
    }
    (OUT / "subtitle_qa.json").write_text(
        json.dumps(subtitle_qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "video_qa.json").write_text(
        json.dumps(
            {
                "input_storyboard": str(STORYBOARD.relative_to(ROOT)),
                "output_video": str(TARGET.relative_to(ROOT)),
                "media": checks,
                "scene_allocation": scene_qa,
                "pcm_master_seconds": round(master_seconds, 4),
                "audio_encoding": "single AAC encode from concatenated PCM",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"DONE {TARGET}", flush=True)
    print(f"SRT  {OUT / 'project4-English.srt'}", flush=True)
    print(f"QA   {OUT / 'video_qa.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-asr",
        action="store_true",
        help="Use sentence word-count subtitle timing instead of local faster-whisper.",
    )
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
