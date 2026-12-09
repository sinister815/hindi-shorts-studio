"""
Multi-voice Hindi Audio & Synced Devanagari ASS Subtitle Generator.
- Tier 1: Rotates across all 3 Gemini TTS models on 429 rate/daily limits.
- Tier 2: Falls back to clean Devanagari edge-tts with 4x retry + backoff
          (prevents Azure/GitHub Actions close code 1006 disconnects).
- Tier 3: Falls back to gTTS (hi-IN) if Microsoft blocks the runner IP.
"""

import asyncio
import os
import re
import subprocess
import time
import wave
from pathlib import Path
from google import genai
from google.genai import types

GEMINI_VOICE_PROFILES = {
    "narrator": {"voice": "Charon",  "style": "Warm, gripping Indian storyteller tone in natural Hindi"},
    "man":      {"voice": "Orus",    "style": "Sincere, emotional Indian adult male dialogue in Hindi"},
    "woman":    {"voice": "Kore",    "style": "Expressive, warm Indian adult female dialogue in Hindi"},
    "elder":    {"voice": "Algenib", "style": "Wise, slightly gravelly elderly Indian man tone in Hindi"},
    "kid":      {"voice": "Puck",    "style": "Energetic, innocent young voice in Hindi"},
    "horror":   {"voice": "Fenrir",  "style": "Slow, eerie, suspenseful low-pitched Hindi horror narration"},
}

TTS_MODEL_POOL = [
    "gemini-3.8-flash-tts",
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-lite-tts",
]


def _probe_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    return float(subprocess.check_output(cmd, text=True).strip())


def _format_ass_time(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = min(int(round((seconds - int(seconds)) * 100)), 99)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _chunk_hindi_text(text: str, words_per_chunk: int = 3) -> list[str]:
    words = text.strip().split()
    if len(words) <= words_per_chunk:
        return [text.strip()]
    return [" ".join(words[i : i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


def _save_audio_bytes(audio_bytes: bytes, out_wav: Path, out_mp3: Path) -> None:
    if audio_bytes[:4] == b"RIFF":
        out_wav.write_bytes(audio_bytes)
    else:
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(audio_bytes)

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(out_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    out_wav.unlink(missing_ok=True)


async def _edge_tts_once(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(str(out_mp3))


def _edge_tts_with_retry(text: str, speaker: str, out_mp3: Path) -> bool:
    voice_map = {
        "narrator": ("hi-IN-MadhurNeural", "+3%", "+0Hz"),
        "man":      ("hi-IN-MadhurNeural", "+0%", "+0Hz"),
        "woman":    ("hi-IN-SwaraNeural",  "+2%", "+0Hz"),
        "elder":    ("hi-IN-MadhurNeural", "-6%", "-4Hz"),
        "kid":      ("hi-IN-SwaraNeural",  "+6%", "+6Hz"),
        "horror":   ("hi-IN-MadhurNeural", "-8%", "-6Hz"),
    }
    voice, rate, pitch = voice_map.get(speaker, voice_map["narrator"])
    alt_voice = "hi-IN-SwaraNeural" if voice == "hi-IN-MadhurNeural" else "hi-IN-MadhurNeural"

    backoff_delays = [2, 4, 7, 10]
    for attempt, delay in enumerate(backoff_delays, 1):
        active_voice = voice if attempt <= 2 else alt_voice
        try:
            out_mp3.unlink(missing_ok=True)
            asyncio.run(_edge_tts_once(text, active_voice, rate, pitch, out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 1000:
                return True
        except Exception as e:
            print(f"  [TTS Fallback] edge-tts attempt {attempt}/4 failed ({type(e).__name__}), retrying in {delay}s...")
            time.sleep(delay)

    return False


def _gtts_fallback(text: str, out_mp3: Path) -> None:
    from gtts import gTTS
    raw_mp3 = out_mp3.with_suffix(".gtts.mp3")
    tts = gTTS(text=text, lang="hi", tld="co.in", slow=False)
    tts.save(str(raw_mp3))
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_mp3), "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_mp3.unlink(missing_ok=True)


def _synthesize_scene(
    client: genai.Client,
    preferred_model: str,
    text: str,
    speaker: str,
    format_key: str,
    out_mp3: Path,
    scene_idx: int = 0,
    gemini_exhausted: bool = False,
) -> bool:
    """
    Returns True if Gemini TTS succeeded, False if it fell back to edge-tts / gTTS.
    """
    profile_key = "horror" if (format_key == "desi_horror_3d" and speaker == "narrator") else speaker
    profile = GEMINI_VOICE_PROFILES.get(profile_key, GEMINI_VOICE_PROFILES["narrator"])

    if not gemini_exhausted:
        pool = [preferred_model] + [m for m in TTS_MODEL_POOL if m != preferred_model]
        use_sys_instruction = True

        for attempt in range(len(pool) * 2):
            active_model = pool[(scene_idx + attempt) % len(pool)]
            try:
                cfg_kwargs = {
                    "response_modalities": ["AUDIO"],
                    "speech_config": types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=profile["voice"]
                            )
                        )
                    ),
                }
                if use_sys_instruction:
                    cfg_kwargs["system_instruction"] = f"Speak in a {profile['style']}."

                response = client.models.generate_content(
                    model=active_model,
                    contents=text,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                audio_bytes = response.candidates[0].content.parts[0].inline_data.data
                _save_audio_bytes(audio_bytes, out_mp3.with_suffix(".wav"), out_mp3)
                return True

            except Exception as e:
                err_str = str(e)
                if "system_instruction" in err_str.lower() or "developer instruction" in err_str.lower():
                    use_sys_instruction = False
                    continue

                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    next_model = pool[(scene_idx + attempt + 1) % len(pool)]
                    if attempt >= len(pool) - 1:
                        match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str)
                        wait_sec = min(float(match.group(1)) + 1.0, 15.0) if match else 10.0
                        print(f"  [TTS] 429 on {active_model}. Switching to {next_model} after {wait_sec:.0f}s...")
                        time.sleep(wait_sec)
                    else:
                        print(f"  [TTS] 429 on {active_model}. Rotating immediately to {next_model}...")
                else:
                    print(f"  [TTS] Error on {active_model} ({e}), rotating...")
                    time.sleep(2)

    # Tier 2: Clean Devanagari edge-tts with retry & backoff
    print(f"  [TTS Fallback] Using clean Devanagari edge-tts for Scene ({speaker})...")
    if _edge_tts_with_retry(text, profile_key, out_mp3):
        time.sleep(1.2)  # Polite pacing so Azure runner IP is not throttled
        return False

    # Tier 3: Ultimate safety net via gTTS Hindi
    print(f"  [TTS Fallback] edge-tts blocked on runner IP, switching to gTTS (hi-IN)...")
    _gtts_fallback(text, out_mp3)
    if not out_mp3.exists() or out_mp3.stat().st_size == 0:
        raise RuntimeError(f"All TTS engines failed to generate {out_mp3}")
    return False


def generate_audio_and_subtitles(script_data: dict, run_dir: Path) -> tuple[list[dict], Path, Path]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY is missing in .env file.")

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )
    preferred_model = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip()

    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    format_key = script_data.get("format", "village_moral_3d")

    scene_timings = []
    ass_events = []
    current_time = 0.0
    concat_lines = []
    gemini_exhausted = False

    for idx, scene in enumerate(script_data["scenes"]):
        sid = scene["scene_id"]
        mp3_path = audio_dir / f"scene_{sid:02d}.mp3"

        if mp3_path.exists() and mp3_path.stat().st_size > 1000:
            print(f"  [TTS] Scene {sid:02d} already exists, reusing.")
        else:
            print(f"  [TTS] Scene {sid:02d} ({scene['speaker']}): {scene['hindi_text'][:45]}...")
            used_gemini = _synthesize_scene(
                client,
                preferred_model,
                scene["hindi_text"],
                scene["speaker"],
                format_key,
                mp3_path,
                scene_idx=idx,
                gemini_exhausted=gemini_exhausted,
            )
            if used_gemini:
                time.sleep(1.5)
            else:
                gemini_exhausted = True

        duration = _probe_duration(mp3_path)

        scene_timings.append({
            "scene_id": sid,
            "audio_path": mp3_path,
            "start": current_time,
            "duration": duration,
        })

        chunks = _chunk_hindi_text(scene["hindi_text"], words_per_chunk=3)
        total_chars = max(sum(len(c) for c in chunks), 1)
        chunk_cursor = current_time

        for chunk in chunks:
            chunk_dur = duration * (len(chunk) / total_chars)
            start_ts = _format_ass_time(chunk_cursor)
            end_ts = _format_ass_time(chunk_cursor + chunk_dur)
            clean_chunk = chunk.replace("\n", " ")
            ass_events.append(
                f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,"
                f"{{\\fscx92\\fscy92\\t(0,90,\\fscx100\\fscy100)}}{clean_chunk}"
            )
            chunk_cursor += chunk_dur

        current_time += duration
        concat_lines.append(f"file '{mp3_path.name}'")

    concat_list_path = audio_dir / "concat.txt"
    concat_list_path.write_text("\n".join(concat_lines), encoding="utf-8")

    full_audio_path = run_dir / "full_audio.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_list_path),
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(full_audio_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ass_header = """[Script Info]
Title: Hindi Shorts Subtitles
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Devanagari,76,&H0000FFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,2,60,60,340,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    subtitles_path = run_dir / "subtitles.ass"
    subtitles_path.write_text(ass_header + "\n".join(ass_events) + "\n", encoding="utf-8")

    print(f"  [TTS] Total audio duration: {current_time:.2f}s -> {full_audio_path}")
    return scene_timings, full_audio_path, subtitles_path