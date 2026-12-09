"""
Generates structured Hindi Shorts story scripts using the free Gemini API.
Includes locked character bible for visual consistency and automatic
multi-model rotation + retry backoff on 503/429 server spikes.
"""

import json
import os
import re
import time
from google import genai
from google.genai import types
from config.formats import FORMATS

SCRIPT_MODEL_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
]


def generate_story_script(topic: str, format_key: str, num_scenes: int = 10) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY is missing in .env / GitHub Secrets.")

    fmt = FORMATS.get(format_key, FORMATS["village_moral_3d"])
    preferred_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    model_pool = [preferred_model] + [m for m in SCRIPT_MODEL_POOL if m != preferred_model]

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are a viral Indian YouTube Shorts scriptwriter and visual director.
Create a gripping 45-to-55 second Hindi Short about: "{topic}"

Format Style: {fmt['name']}
Tone: {fmt['story_tone']}
Target Audience: General Indian adult/family audience (18-45), NOT kids.

STRICT RULES:
1. Total scenes: exactly {num_scenes} scenes.
2. Scene 1 MUST be a shocking or emotional 3-second hook that stops viewers from scrolling.
3. Mix narration with 2-4 short character dialogues so it feels like a real mini-episode.
4. Final scene MUST have a twist/karma payoff and a short Hindi comment-bait question.
5. All "hindi_text" MUST be in clean Devanagari script (natural spoken Hindi, 8 to 16 words per scene).
6. Define a locked "character_bible" in English describing the main character(s) clothing, age, hair, and features so every image looks like the SAME person.
7. For each scene's "image_prompt", describe ONE clear visual moment in English (no text inside images) and alternate shot_type ("wide", "medium", "closeup") and camera_motion ("zoom_in", "zoom_out", "pan_left", "pan_right").
8. Allowed "speaker" values: "narrator", "man", "woman", "elder", "kid"{', "horror"' if format_key == 'desi_horror_3d' else ''}.

Return ONLY valid JSON matching this exact schema:
{{
  "title": "Catchy Hinglish/Hindi YouTube Short Title #shorts",
  "description": "2-line Hindi/Hinglish description with hashtags",
  "tags": ["hindi story", "moral story", "shorts", "indian stories"],
  "format": "{format_key}",
  "character_bible": "Locked visual description of main characters in English",
  "bgm_mood": "{fmt['default_bgm']}",
  "scenes": [
    {{
      "scene_id": 1,
      "speaker": "narrator",
      "hindi_text": "Devanagari Hindi dialogue or narration here",
      "shot_type": "closeup",
      "camera_motion": "zoom_in",
      "image_prompt": "English visual scene description featuring the main character"
    }}
  ]
}}
"""

    last_err = None
    total_attempts = len(model_pool) * 2

    for attempt in range(total_attempts):
        active_model = model_pool[attempt % len(model_pool)]
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.8,
                ),
            )
            raw_text = response.text.strip()
            raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
            raw_text = re.sub(r"\s*```$", "", raw_text)

            data = json.loads(raw_text)
            data["format"] = format_key
            return data

        except Exception as e:
            last_err = e
            next_model = model_pool[(attempt + 1) % len(model_pool)]
            wait_sec = 3 if attempt < len(model_pool) else 10
            print(
                f"  [SCRIPT] {active_model} unavailable ({type(e).__name__}). "
                f"Rotating to {next_model} in {wait_sec}s..."
            )
            time.sleep(wait_sec)

    raise RuntimeError(f"All Gemini script models failed after {total_attempts} attempts: {last_err}")