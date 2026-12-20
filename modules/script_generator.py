"""
Generates structured Hindi Shorts story scripts using the free Gemini API
with automatic v1beta model discovery, 503/429 backoff, and a zero-cost
Cloudflare Workers AI (Llama 3.3 70B) fallback.
- title & description: strictly Hinglish (Roman English letters, no Devanagari)
- scenes[].hindi_text: clean Devanagari script (for TTS & ASS subtitles)
- Injects weekly real-channel learnings from channel_learnings.json if available
"""

import json
import os
import re
import time
import requests
from google import genai
from google.genai import types

from config.formats import FORMATS
from modules.virality_evaluator import load_channel_learnings_context

SCRIPT_MODEL_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def _contains_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def _extract_json(raw_text: str):
    clean = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip())
    clean = re.sub(r"\s*```$", "", clean)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\})", clean, flags=re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def _parse_and_validate(raw_payload: str | dict, format_key: str) -> dict:
    if isinstance(raw_payload, dict):
        data = raw_payload
    else:
        data = _extract_json(raw_payload)

    if not isinstance(data.get("scenes"), list) or len(data["scenes"]) == 0:
        raise ValueError("Script JSON missing valid 'scenes' list.")

    data["format"] = format_key
    data.setdefault("bgm_mood", FORMATS.get(format_key, FORMATS["village_moral_3d"])["default_bgm"])
    return data


def _transliterate_metadata_to_hinglish(
    data: dict,
    client: genai.Client | None,
    preferred_model: str | None = None,
) -> dict:
    """
    Safety net: if an LLM accidentally leaks Devanagari into title or description,
    transliterate only those two fields into natural Hinglish (Roman script).
    """
    title = (data.get("title") or "").strip()
    desc = (data.get("description") or "").strip()
    if not (_contains_devanagari(title) or _contains_devanagari(desc)):
        return data

    fix_prompt = (
        "Convert ONLY the Devanagari words in the title and description below into "
        "natural, catchy Hinglish (Hindi written in English/Roman letters A-Z). "
        "Keep emojis, hashtags, and meaning intact. Zero Devanagari characters allowed.\n"
        f"Title: {title}\n"
        f"Description: {desc}\n\n"
        'Return ONLY valid JSON: {"title": "...", "description": "..."}'
    )

    if client is not None:
        models_to_try = [preferred_model] if preferred_model else []
        models_to_try += [m for m in SCRIPT_MODEL_POOL[:3] if m not in models_to_try]

        for model_name in models_to_try:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=fix_prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.3,
                    ),
                )
                fixed = _extract_json(resp.text)
                if fixed.get("title") and not _contains_devanagari(fixed["title"]):
                    data["title"] = fixed["title"].strip()
                if fixed.get("description") and not _contains_devanagari(fixed["description"]):
                    data["description"] = fixed["description"].strip()
                return data
            except Exception:
                continue

    # Cloudflare fallback for metadata transliteration
    account_id = os.getenv("CF_ACCOUNT_ID")
    api_token = os.getenv("CF_API_TOKEN")
    if account_id and api_token:
        try:
            url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/meta/llama-3.3-70b-instruct-fp8-fast"
            headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
            resp = requests.post(
                url,
                headers=headers,
                json={
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return ONLY valid JSON with Hinglish (Roman script, NO Devanagari).",
                        },
                        {"role": "user", "content": fix_prompt},
                    ],
                    "max_tokens": 400,
                    "temperature": 0.2,
                },
                timeout=45,
            )
            if resp.ok:
                fixed = _extract_json(resp.json()["result"]["response"])
                if fixed.get("title") and not _contains_devanagari(fixed["title"]):
                    data["title"] = fixed["title"].strip()
                if fixed.get("description") and not _contains_devanagari(fixed["description"]):
                    data["description"] = fixed["description"].strip()
        except Exception:
            pass

    return data


def _discover_live_flash_models(client: genai.Client) -> list[str]:
    discovered = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            methods = (
                getattr(m, "supported_actions", None)
                or getattr(m, "supported_generation_methods", None)
                or []
            )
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
                            "Return ONLY valid JSON matching the exact schema requested. "
                            "Write 'title' and 'description' strictly in Hinglish (Roman English letters A-Z, NO Devanagari). "
                            "Write 'scenes[].hindi_text' strictly in clean Devanagari Hindi script."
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


def generate_story_script(topic: str, format_key: str, num_scenes: int = 8) -> dict:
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

    learnings_ctx = load_channel_learnings_context()
    learnings_block = (
        f"\nREAL CHANNEL FEEDBACK FROM PAST SHORTS (strictly follow):\n{learnings_ctx}\n"
        if learnings_ctx else ""
    )

    prompt = f"""
You are a viral Indian YouTube Shorts scriptwriter and visual director.
Create a gripping 35-to-50 second Hindi Short about: "{topic}"

Format Style: {fmt['name']}
Tone: {fmt['story_tone']}
Target Audience: General Indian adult/family audience (18-45), NOT kids.

STRICT RULES:
1. Total scenes: exactly {num_scenes} scenes.
2. Scene 1 MUST be a shocking or emotional 2-second cold-open hook that stops viewers from scrolling (NO greetings or slow intro).
3. Mix narration with 2-4 short character dialogues so it feels like a real mini-episode.
4. Final scene MUST have a twist/karma payoff and a short Hindi comment-bait question (e.g. yes/no or moral dilemma).
5. "title" MUST be written strictly in Hinglish (natural spoken Hindi using English/Roman letters A-Z ONLY — NO Devanagari script), under 75 characters, with 1 relevant emoji and #shorts at the end.
6. "description" MUST be written strictly in Hinglish (English/Roman letters A-Z ONLY — NO Devanagari script): 2 short catchy lines including a question to spark comments, followed by 3-5 relevant hashtags.
7. All "hindi_text" inside "scenes" MUST stay in clean Devanagari script (natural spoken Hindi, 7 to 12 words per scene so total video stays tight under 52 seconds).
8. Define a locked "character_bible" in English describing the main character(s) clothing, age, hair, and features so every image looks like the SAME person.
9. For each scene's "image_prompt", describe ONE clear visual moment in English (no text inside images) and alternate shot_type ("wide", "medium", "closeup") and camera_motion ("zoom_in", "zoom_out", "pan_left", "pan_right").
10. Allowed "speaker" values: "narrator", "man", "woman", "elder", "kid"{', "horror"' if format_key == 'desi_horror_3d' else ''}.
{learnings_block}
Return ONLY valid JSON matching this exact schema:
{{
  "title": "Garib Kisan Ki Imaandari Aur Sone Ka Thaila 😱 #shorts",
  "description": "Jab ek garib kisan ko khet mein mila sone ka thaila, toh usne jo kiya sabka dil jeet lega! Kya aap bhi aisa karte? Comment mein batao.\n#hindikahaniya #moralstory #hindistory #shorts",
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
            data = _parse_and_validate(response.text, format_key)
            return _transliterate_metadata_to_hinglish(data, client, preferred_model=active_model)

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
    data = _generate_via_cloudflare(prompt, format_key)
    return _transliterate_metadata_to_hinglish(data, client)