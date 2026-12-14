"""
Generates structured Hindi Shorts story scripts using the free Gemini API
with automatic v1beta model discovery, 503/429 backoff, and a zero-cost
Cloudflare Workers AI (Llama 3.3 70B) fallback.
"""

import json
import os
import re
import time
import requests
from google import genai
from google.genai import types
from config.formats import FORMATS

SCRIPT_MODEL_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def _parse_and_validate(raw_payload: str | dict, format_key: str) -> dict:
    if isinstance(raw_payload, dict):
        data = raw_payload
    else:
        clean = re.sub(r"^```(?:json)?\s*", "", raw_payload.strip())
        clean = re.sub(r"\s*```$", "", clean)
        data = json.loads(clean)

    if not isinstance(data.get("scenes"), list) or len(data["scenes"]) == 0:
        raise ValueError("Script JSON missing valid 'scenes' list.")

    data["format"] = format_key
    data.setdefault("bgm_mood", FORMATS.get(format_key, FORMATS["village_moral_3d"])["default_bgm"])
    return data


def _discover_live_flash_models(client: genai.Client) -> list[str]:
    discovered = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if "flash" in name and "tts" not in name and "image" not in name:
                if not methods or "generateContent" in methods:
                    discovered.append(name)
    except Exception:
        pass
    return discovered


def _generate_via_cloudflare(prompt: str, format_key: str) -> dict:
    account_id = os.getenv("CF_ACCOUNT_ID")
    api_token = os.getenv("CF_API_TOKEN")
    if not account_id or not api_token:
        raise RuntimeError("CF_ACCOUNT_ID / CF_API_TOKEN not configured for script fallback.")

    cf_models = [
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "@cf/qwen/qwen2.5-72b-instruct",
    ]
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }

    last_err = None
    for cf_model in cf_models:
        try:
            print(f"  [SCRIPT Fallback] Generating Hindi script via Cloudflare ({cf_model})...")
            url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{cf_model}"
            payload = {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a viral Indian YouTube Shorts scriptwriter. "
                            "Return ONLY valid JSON matching the exact schema requested, "
                            "with natural Devanagari Hindi in title and hindi_text."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 2500,
                "temperature": 0.75,
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")

            body = resp.json()
            raw_out = body["result"]["response"]
            return _parse_and_validate(raw_out, format_key)
        except Exception as e:
            last_err = e
            print(f"  [SCRIPT Fallback] {cf_model} failed ({e})")

    raise RuntimeError(f"Cloudflare script fallback failed: {last_err}")


def generate_story_script(topic: str, format_key: str, num_scenes: int = 10) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY is missing in .env / GitHub Secrets.")

    fmt = FORMATS.get(format_key, FORMATS["village_moral_3d"])
    preferred_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    active_pool = [preferred_model] + [m for m in SCRIPT_MODEL_POOL if m != preferred_model]

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )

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
5. "title" MUST be written in catchy Devanagari Hindi (with 1 relevant emoji and #shorts at the end).
6. All "hindi_text" MUST be in clean Devanagari script (natural spoken Hindi, 7 to 13 words per scene so total video stays under 58 seconds).
7. Define a locked "character_bible" in English describing the main character(s) clothing, age, hair, and features so every image looks like the SAME person.
8. For each scene's "image_prompt", describe ONE clear visual moment in English (no text inside images) and alternate shot_type ("wide", "medium", "closeup") and camera_motion ("zoom_in", "zoom_out", "pan_left", "pan_right").
9. Allowed "speaker" values: "narrator", "man", "woman", "elder", "kid"{', "horror"' if format_key == 'desi_horror_3d' else ''}.

Return ONLY valid JSON matching this exact schema:
{{
  "title": "ग़रीब किसान की ईमानदारी और सोने का थैला 😱 #shorts",
  "description": "2-line Hindi/Hinglish description with hashtags",
  "tags": ["hindi story", "moral story", "hindi kahaniya", "shorts", "indian stories"],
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
    discovered_checked = False
    attempt = 0

    while active_pool and attempt < 8:
        active_model = active_pool[attempt % len(active_pool)]
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.8,
                ),
            )
            return _parse_and_validate(response.text, format_key)

        except Exception as e:
            last_err = e
            err_str = str(e)

            if "404" in err_str or "NOT_FOUND" in err_str:
                print(f"  [SCRIPT] {active_model} not available (404), removing from pool...")
                active_pool = [m for m in active_pool if m != active_model]
                if not active_pool and not discovered_checked:
                    discovered_checked = True
                    active_pool = _discover_live_flash_models(client)
                continue

            attempt += 1
            if not discovered_checked and attempt == len(active_pool):
                discovered_checked = True
                for m in _discover_live_flash_models(client):
                    if m not in active_pool:
                        active_pool.append(m)

            next_model = active_pool[attempt % len(active_pool)]
            wait_sec = 3 if attempt <= len(active_pool) else 8
            print(
                f"  [SCRIPT] {active_model} unavailable ({type(e).__name__}). "
                f"Rotating to {next_model} in {wait_sec}s..."
            )
            time.sleep(wait_sec)

    print(f"  [SCRIPT] Gemini pool exhausted ({last_err}). Switching to Cloudflare Workers AI...")
    return _generate_via_cloudflare(prompt, format_key)