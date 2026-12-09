"""
Manages the unattended topic queue (topics.json) with deduplication
and automatic Gemini topic generation when pending topics run low.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from google import genai
from google.genai import types
from config.formats import FORMATS

DEFAULT_TOPICS_FILE = Path("topics.json")


def _load_db(topics_path: Path = DEFAULT_TOPICS_FILE) -> dict:
    if topics_path.exists():
        return json.loads(topics_path.read_text(encoding="utf-8"))
    return {"pending": [], "completed": []}


def _save_db(db: dict, topics_path: Path = DEFAULT_TOPICS_FILE) -> None:
    topics_path.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")


def replenish_topics_via_gemini(
    db: dict,
    preferred_format: str | None = None,
    count: int = 8,
) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        return db

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)

    existing_titles = [
        item["topic"] for item in (db.get("pending", []) + db.get("completed", []))
    ][-40:]

    allowed_formats = [preferred_format] if preferred_format in FORMATS else list(FORMATS.keys())

    prompt = f"""
You are a viral Indian YouTube Shorts content strategist.
Generate {count} brand-new, high-retention Hindi Shorts story ideas across these formats: {allowed_formats}.

DO NOT repeat or closely paraphrase any of these already-used topics:
{json.dumps(existing_titles, ensure_ascii=False)}

Rules:
- Each item must have a "format" (one of {allowed_formats}) and a short "topic" in Hinglish or Hindi.
- Make every story emotionally gripping, twist-driven, or relatable for Indian audiences (18-45).
- Return ONLY a valid JSON array of objects:
[
  {{"format": "village_moral_3d", "topic": "Garib rikshawale ki imaandari aur crorepati seth"}}
]
"""
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.9,
            ),
        )
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip())
        ideas = json.loads(raw)
        seen = {t.lower().strip() for t in existing_titles}
        added = 0
        for item in ideas:
            fmt = item.get("format", "village_moral_3d")
            top = (item.get("topic") or "").strip()
            if fmt in FORMATS and top and top.lower() not in seen:
                db["pending"].append({"format": fmt, "topic": top})
                seen.add(top.lower())
                added += 1
        print(f"  [TOPICS] Auto-generated {added} fresh story topics via Gemini.")
    except Exception as e:
        print(f"  [TOPICS] Auto-replenish warning: {e}")

    return db


def pop_next_topic(
    preferred_format: str | None = None,
    topics_path: Path = DEFAULT_TOPICS_FILE,
) -> tuple[str, str]:
    """
    Returns (format_key, topic) from topics.json without removing it yet.
    Call mark_topic_completed() once rendering finishes so failed runs never lose topics.
    """
    db = _load_db(topics_path)

    if len(db.get("pending", [])) < 3:
        db = replenish_topics_via_gemini(db, preferred_format=preferred_format, count=8)
        _save_db(db, topics_path)

    for item in db.get("pending", []):
        if not preferred_format or item.get("format") == preferred_format:
            return item["format"], item["topic"]

    if db.get("pending"):
        first = db["pending"][0]
        return first["format"], first["topic"]

    # Ultimate fallback if offline and queue empty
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
