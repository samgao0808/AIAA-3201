"""Assemble the authorized two-speaker narration without stretching its timing.

Reuses the checked single-speaker assembly pipeline while keeping original
frames, narration, and output untouched. Run --frames-only before voice clips
are ready; run without flags once all nine WAV and ASR files are available.
"""
from pathlib import Path
import argparse
import json
import math
import shutil
import wave

from PIL import Image, ImageDraw, ImageFont
import assemble_hkust_video as base

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp/video-duo"
WORK = ROOT / "tmp/video-duo-assembly"
OUT = ROOT / "output/video-duo"
OLD_FRAMES = ROOT / "tmp/video-hkustgz"
SPEAKERS = ["Xingjian LI"] * 5 + ["Xiangnan GAO"] * 4
PAUSES = [0.6] * 9
PAUSES[4] += 1.0
FPS = 30


def prepare_frames():
    """Add a quiet speaker label in the unused center of each content footer."""
    SOURCE.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
    for index, speaker in enumerate(SPEAKERS):
        for phase in range(3):
            source = OLD_FRAMES / f"scene-{index:02d}-{phase}.png"
            with Image.open(source) as original:
                image = original.convert("RGB")
            if image.size != (1920, 1080):
                raise ValueError(f"Unexpected frame dimensions: {source}")
            if index:
                draw = ImageDraw.Draw(image)
                label = f"Speaker: {speaker}"
                width = draw.textlength(label, font=font)
                draw.text(((1920 - width) / 2, 910), label, font=font, fill="#003366")
            image.save(SOURCE / source.name)


def read_story():
    story = json.loads((SOURCE / "storyboard.json").read_text(encoding="utf-8"))
    if len(story.get("scenes", [])) != 9:
        raise ValueError("The two-speaker version requires the existing nine scenes")
    for index, scene in enumerate(story["scenes"]):
        if not scene.get("narration", "").strip():
            raise ValueError(f"Missing scene {index} narration")
        scene["speaker"] = SPEAKERS[index]
    return story


def wav_seconds(path):
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def timing_plan(durations):
    counts = [math.ceil((duration + pause) * FPS - 1e-8)
              for duration, pause in zip(durations, PAUSES)]
    starts = []
    cursor = 0
    for count in counts:
        starts.append(cursor / FPS)
        cursor += count
    return counts, starts, cursor / FPS


def stage_audio(story):
    """Normalize each source clip to the same loudness without changing speech speed."""
    WORK.mkdir(parents=True, exist_ok=True)
    ffmpeg = base.find_program("ffmpeg")
    records = []
    for index in range(9):
        source = SOURCE / f"qwen-{index:02d}.wav"
        if not source.is_file():
            raise FileNotFoundError(f"Voice clip is not ready: {source}")
        duration = wav_seconds(source)
        if duration <= 1:
            raise ValueError(f"Voice clip is too short: {source}")
        target = WORK / source.name
        # Pad/trim only to the original sample duration after the loudnorm
        # filter's resampling; narration is never sped up or slowed down.
        filters = (f"loudnorm=I=-18:TP=-2:LRA=9,aresample=48000,"
                   f"apad,atrim=duration={duration:.9f}")
        base.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                  "-i", str(source), "-af", filters, "-ac", "1", "-ar", "48000",
                  "-c:a", "pcm_s16le", str(target)])
        words, _ = base.read_asr_cache(source)
        if words:
            # copyfile sets a new mtime, proving it belongs to this staged WAV;
            # loudness normalization preserves original timestamp positions.
            shutil.copyfile(source.with_suffix(".asr.json"), target.with_suffix(".asr.json"))
        else:
            stale = target.with_suffix(".asr.json")
            if stale.exists():
                stale.unlink()
        for phase in range(3):
            name = f"scene-{index:02d}-{phase}.png"
            shutil.copyfile(SOURCE / name, WORK / name)
        records.append({"scene": index, "speaker": SPEAKERS[index],
                        "source_seconds": duration, "staged_seconds": wav_seconds(target),
                        "loudness_target_lufs": -18, "peak_target_dbtp": -2,
                        "asr_cache_reused": bool(words)})
    (WORK / "storyboard.json").write_text(json.dumps(story, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def build(args):
    prepare_frames()
    if args.frames_only:
        print(f"Prepared 27 speaker-labelled frames in {SOURCE}")
        return
    story = read_story()
    records = stage_audio(story)
    durations = [record["staged_seconds"] for record in records]
    frame_counts, starts, total_seconds = timing_plan(durations)
    OUT.mkdir(parents=True, exist_ok=True)
    base.WORK = WORK
    base.OUT = OUT
    base.STORYBOARD = WORK / "storyboard.json"
    base.TARGET = OUT / "project4-XingjianLIXiangnanGAO-duo.mp4"
    base.TARGET_FRAMES = sum(frame_counts)
    base.TARGET_SECONDS = total_seconds
    base.INTER_SCENE_PAUSE = 0.0
    base.MAX_TEMPO = 1.000001
    base.read_storyboard = lambda: story
    base.allocate_frames = lambda _weights: list(frame_counts)
    original_run = base.run

    def run_natural(command, *, cwd=None):
        command = list(command)
        if "-af" in command:
            position = command.index("-af")
            effect = command[position + 1]
            if effect.startswith("atempo="):
                if abs(float(effect.split("=", 1)[1]) - 1.0) > 1e-6:
                    raise ValueError("Two-speaker narration must remain at natural speed")
                del command[position:position + 2]
        return original_run(command, cwd=cwd)

    base.run = run_natural
    base.build(argparse.Namespace(no_asr=args.no_asr))
    qa_path = OUT / "video_qa.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    qa["media"]["pause_policy"] = "natural speed; 0.6s per scene plus 1.0s at the speaker handoff, rounded to video frames"
    for index, item in enumerate(qa["scene_allocation"]):
        item["speaker"] = SPEAKERS[index]
        item["planned_pause_seconds"] = PAUSES[index]
    qa["speaker_handoff"] = {"from": SPEAKERS[4], "to": SPEAKERS[5],
                             "picture_and_second_speaker_start_seconds": starts[5],
                             "first_speaker_end_seconds": starts[4] + durations[4],
                             "pause_seconds": starts[5] - starts[4] - durations[4]}
    qa["normalization"] = records
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    subtitle_path = OUT / "subtitle_qa.json"
    subtitle_qa = json.loads(subtitle_path.read_text(encoding="utf-8"))
    for index, item in enumerate(subtitle_qa["scenes"]):
        item["speaker"] = SPEAKERS[index]
        item["planned_pause_seconds"] = PAUSES[index]
    subtitle_qa["style"]["bottom_margin_pixels"] = int(base.SUBTITLE_STYLE.split(",")[-2])
    subtitle_path.write_text(json.dumps(subtitle_qa, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "narration-English.txt").write_text("\n\n".join(
        f"{index + 1}. {scene.get('title', scene.get('id', 'Scene'))}\n"
        f"Speaker: {SPEAKERS[index]}\nStart: {starts[index]:.2f} seconds\n{scene['narration']}"
        for index, scene in enumerate(story["scenes"])) + "\n", encoding="utf-8")
    (OUT / "storyboard.json").write_text(json.dumps(story, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Natural duration: {total_seconds:.3f}s; handoff: {starts[5]:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-only", action="store_true")
    parser.add_argument("--no-asr", action="store_true")
    build(parser.parse_args())
