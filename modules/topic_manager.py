"""
Manages the unattended topic queue (topics.json) with deduplication,
virality scoring, and AI-assisted topic discovery when pending topics run low.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from modules.virality_evaluator import (
    discover_and_score_topics,
    evaluate_pending_topics,
    fetch_india_google_trends,
    fetch_youtube_short_benchmarks,
)

DEFAULT_TOPICS_FILE = Path("topics.json")


def _load_db(topics_path: Path = DEFAULT_TOPICS_FILE) -> dict:
    if topics_path.exists():
        return json.loads(topics_path.read_text(encoding="utf-8"))
    return {"pending": [], "completed": []}


def _save_db(db: dict, topics_path: Path = DEFAULT_TOPICS_FILE) -> None:
    topics_path.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")


def pop_next_topic_with_meta(
    preferred_format: str | None = None,
    topics_path: Path = DEFAULT_TOPICS_FILE,
    use_evaluator: bool = True,
) -> tuple[str, str, dict]:
    """
    Picks the highest virality-scored topic from topics.json (auto-scoring unscored
    items and replenishing when pending drops below 5). Does not remove it yet.
    """
    db = _load_db(topics_path)
    pending = db.get("pending", [])
    completed_topics = [it.get("topic", "") for it in db.get("completed", [])]
    existing_all = [it.get("topic", "") for it in pending] + completed_topics

    if use_evaluator:
        trends = fetch_india_google_trends(limit=10)
        yt_benchmarks = fetch_youtube_short_benchmarks(preferred_format)

        if pending:
            pending = evaluate_pending_topics(
                pending,
                completed_topics=completed_topics,
                trends=trends,
                yt_benchmarks=yt_benchmarks,
            )

        if len(pending) < 5:
            print("  [TOPICS] Pending queue low; hunting & scoring fresh viral candidates...")
            fresh = discover_and_score_topics(
                existing_topics=existing_all,
                preferred_format=preferred_format,
                count=12,
                trends=trends,
                yt_benchmarks=yt_benchmarks,
            )
            pending.extend(fresh[:8])
            pending.sort(key=lambda x: x.get("virality_score", 0), reverse=True)

        db["pending"] = pending
        _save_db(db, topics_path)

        matching = [it for it in pending if not preferred_format or it.get("format") == preferred_format]
        chosen = matching[0] if matching else (pending[0] if pending else None)
        if chosen:
            meta = dict(chosen)
            meta["yt_benchmarks"] = yt_benchmarks
            return chosen["format"], chosen["topic"], meta

    for item in pending:
        if not preferred_format or item.get("format") == preferred_format:
            return item["format"], item["topic"], dict(item)
    if pending:
        return pending[0]["format"], pending[0]["topic"], dict(pending[0])

    fallback_fmt = preferred_format or "village_moral_3d"
    return fallback_fmt, "Garib kisan aur uski imaandari ka fal", {}


def pop_next_topic(
    preferred_format: str | None = None,
    topics_path: Path = DEFAULT_TOPICS_FILE,
) -> tuple[str, str]:
    fmt, topic, _ = pop_next_topic_with_meta(
        preferred_format=preferred_format,
        topics_path=topics_path,
        use_evaluator=os.getenv("ENABLE_VIRALITY_EVAL", "true").lower() == "true",
    )
    return fmt, topic


def mark_topic_completed(
    format_key: str,
    topic: str,
    title: str = "",
    r2_url: str | None = None,
    youtube_url: str | None = None,
    virality_score: int | None = None,
    hook_score: int | None = None,
    hashtags: list[str] | None = None,
    topics_path: Path = DEFAULT_TOPICS_FILE,
) -> None:
    db = _load_db(topics_path)
    db["pending"] = [
        item for item in db.get("pending", [])
        if item.get("topic", "").strip().lower() != topic.strip().lower()
    ]
    entry = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "format": format_key,
        "topic": topic,
        "title": title,
        "r2_url": r2_url,
        "youtube_url": youtube_url,
    }
    if virality_score is not None:
        entry["virality_score"] = virality_score
    if hook_score is not None:
        entry["hook_score"] = hook_score
    if hashtags:
        entry["hashtags"] = hashtags

    db.setdefault("completed", []).append(entry)
    _save_db(db, topics_path)