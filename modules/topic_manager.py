"""
Manages the unattended topic queue (topics.json) with deduplication
and automatic Gemini + Cloudflare AI topic generation when pending topics run low.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import requests
from google import genai
from google.genai import types
from config.formats import FORMATS

DEFAULT_TOPICS_FILE = Path("topics.json")
TOPIC_MODEL_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def _load_db(topics_path: Path = DEFAULT_TOPICS_FILE) -> dict:
    if topics_path.exists():
        return json.loads(topics_path.read_text(encoding="utf-8"))
    return {"pending": [], "completed": []}


def _save_db(db: dict, topics_path: Path = DEFAULT_TOPICS_FILE) -> None:
    topics_path.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_unique_ideas(db: dict, raw_text: str, existing_titles: list[str]) -> int:
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
    ideas = json.loads(clean)
    seen = {t.lower().strip() for t in existing_titles}
    added = 0
    for item in ideas:
        fmt = item.get("format", "village_moral_3d")
        top = (item.get("topic") or "").strip()
        if fmt in FORMATS and top and top.lower() not in seen:
            db["pending"].append({"format": fmt, "topic": top})
            seen.add(top.lower())
            added += 1
    return added


def replenish_topics_via_ai(
    db: dict,
    preferred_format: str | None = None,
    count: int = 10,
) -> dict:
    existing_titles = [
        item["topic"] for item in (db.get("pending", []) + db.get("completed", []))
    ][-50:]

    allowed_formats = [preferred_format] if preferred_format in FORMATS else list(FORMATS.keys())

    prompt = f"""
You are a viral Indian YouTube Shorts content strategist.
Generate {count} brand-new, high-retention Hindi Shorts story ideas balanced across these formats: {allowed_formats}.

DO NOT repeat or closely paraphrase any of these already-used topics:
{json.dumps(existing_titles, ensure_ascii=False)}

Rules:
- Each item must have a "format" (one of {allowed_formats}) and a short "topic" in Hinglish (Hindi written in Roman English letters only, NO Devanagari).
- Make every story emotionally gripping, twist-driven, or relatable for Indian audiences (18-45).
- Return ONLY a valid JSON array of objects:
[
  {{"format": "village_moral_3d", "topic": "Garib rikshawale ki imaandari aur crorepati seth"}}
]
"""

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your_gemini_api_key_here":
        preferred_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        pool = [preferred_model] + [m for m in TOPIC_MODEL_POOL if m != preferred_model]
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})

        for model_name in pool:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.9,
                    ),
                )
                added = _append_unique_ideas(db, resp.text, existing_titles)
                print(f"  [TOPICS] Auto-generated {added} fresh story topics via {model_name}.")
                return db
            except Exception as e:
                print(f"  [TOPICS] {model_name} warning: {e}")

    # Cloudflare Workers AI fallback for topic replenishment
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
                        {"role": "system", "content": "Return ONLY a valid JSON array of story topic objects."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 1200,
                    "temperature": 0.85,
                },
                timeout=60,
            )
            resp.raise_for_status()
            added = _append_unique_ideas(db, resp.json()["result"]["response"], existing_titles)
            print(f"  [TOPICS] Auto-generated {added} fresh story topics via Cloudflare Llama-3.3.")
        except Exception as e:
            print(f"  [TOPICS] Cloudflare topic replenish warning: {e}")

    return db


def pop_next_topic(
    preferred_format: str | None = None,
    topics_path: Path = DEFAULT_TOPICS_FILE,
) -> tuple[str, str]:
    db = _load_db(topics_path)

    if len(db.get("pending", [])) < 4:
        db = replenish_topics_via_ai(db, preferred_format=preferred_format, count=10)
        _save_db(db, topics_path)

    for item in db.get("pending", []):
        if not preferred_format or item.get("format") == preferred_format:
            return item["format"], item["topic"]

    if db.get("pending"):
        first = db["pending"][0]
        return first["format"], first["topic"]

    return preferred_format or "village_moral_3d", "Garib kisan aur uski imaandari ka fal"


def mark_topic_completed(
    format_key: str,
    topic: str,
    title: str = "",
    r2_url: str | None = None,
    youtube_url: str | None = None,
    topics_path: Path = DEFAULT_TOPICS_FILE,
) -> None:
    db = _load_db(topics_path)
    db["pending"] = [
        item for item in db.get("pending", [])
        if item.get("topic", "").strip().lower() != topic.strip().lower()
    ]
    db.setdefault("completed", []).append(
        {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "format": format_key,
            "topic": topic,
            "title": title,
            "r2_url": r2_url,
            "youtube_url": youtube_url,
        }
    )
    _save_db(db, topics_path)