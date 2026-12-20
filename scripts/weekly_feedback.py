"""
Weekly YouTube Shorts Performance Feedback Loop & Failure Diagnostician.

Pulls real metrics for completed Shorts listed in topics.json, compares each video
against your channel's own medians (so outliers never skew the baseline), inspects
retention curves and Shorts-feed traffic for the worst performers, diagnoses WHY
they underperformed, and writes channel_learnings.json so script_generator.py and
virality_evaluator.py automatically improve upcoming Shorts.

Scopes:
  - Full diagnostics (recommended): YOUTUBE_REFRESH_TOKEN with
    youtube.upload + yt-analytics.readonly (re-run scripts/get_youtube_token.py once).
  - Fallback mode: public stats via YOUTUBE_API_KEY if Analytics scope isn't granted yet.
"""

import json
import os
import re
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

TOPICS_FILE = Path("topics.json")
LEARNINGS_FILE = Path("channel_learnings.json")
EVAL_MODEL_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def _extract_video_id(url: str | None) -> str | None:
    if not url:
        return None
    m = re.search(r"(?:shorts/|v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def _parse_iso_duration(iso_str: str) -> int | None:
    """Converts ISO 8601 duration (e.g. PT48S, PT1M14S) to integer seconds."""
    if not iso_str:
        return None
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso_str.strip())
    if not m:
        return None
    h, mins, secs = (int(x or 0) for x in m.groups())
    return h * 3600 + mins * 60 + secs


def _safe_median(values: list[float]) -> float:
    clean = [float(v) for v in values if v is not None]
    return round(statistics.median(clean), 2) if clean else 0.0


def _contains_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def _load_completed_shorts(topics_path: Path = TOPICS_FILE) -> list[dict]:
    if not topics_path.exists():
        return []
    db = json.loads(topics_path.read_text(encoding="utf-8"))
    items = []
    seen = set()
    for entry in db.get("completed", []):
        vid = _extract_video_id(entry.get("youtube_url"))
        if not vid or vid in seen:
            continue
        seen.add(vid)
        items.append({
            "video_id": vid,
            "youtube_url": entry.get("youtube_url"),
            "completed_at": entry.get("completed_at", ""),
            "format": entry.get("format", "unknown"),
            "topic": entry.get("topic", ""),
            "title": entry.get("title", ""),
            "virality_score": entry.get("virality_score"),
            "hook_score": entry.get("hook_score"),
            "hashtags": entry.get("hashtags", []),
        })
    return items


def _get_analytics_access_token() -> tuple[str | None, str | None]:
    """Refreshes OAuth access token for yt-analytics.readonly. Returns (token, error_msg)."""
    client_id = (os.getenv("YOUTUBE_CLIENT_ID") or "").strip()
    client_secret = (os.getenv("YOUTUBE_CLIENT_SECRET") or "").strip()
    refresh_token = (os.getenv("YOUTUBE_REFRESH_TOKEN") or "").strip()
    if not (client_id and client_secret and refresh_token):
        return None, "YouTube OAuth secrets not set."

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        creds = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=client_id,
            client_secret=client_secret,
            scopes=["https://www.googleapis.com/auth/yt-analytics.readonly"],
        )
        creds.refresh(Request())
        return creds.token, None
    except Exception as e:
        return None, str(e)


def _fetch_public_video_details(video_ids: list[str]) -> dict[str, dict]:
    """Optional Data API v3 lookup using YOUTUBE_API_KEY (~1 unit per 50 videos)."""
    yt_key = (os.getenv("YOUTUBE_API_KEY") or "").strip()
    if not yt_key or not video_ids:
        return {}

    out: dict[str, dict] = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        try:
            resp = requests.get(
                "https://www.googleapis.com/youtube/v3/videos",
                params={
                    "part": "snippet,contentDetails,statistics",
                    "id": ",".join(batch),
                    "key": yt_key,
                },
                timeout=20,
            )
            if not resp.ok:
                print(f"  [FEEDBACK] Data API videos.list warning (HTTP {resp.status_code}).")
                continue
            for v in resp.json().get("items", []):
                vid = v["id"]
                snip = v.get("snippet", {})
                stats = v.get("statistics", {})
                out[vid] = {
                    "duration_sec": _parse_iso_duration(v.get("contentDetails", {}).get("duration", "")),
                    "public_views": int(stats.get("viewCount", 0)),
                    "public_likes": int(stats.get("likeCount", 0)),
                    "public_comments": int(stats.get("commentCount", 0)),
                    "published_at": snip.get("publishedAt", ""),
                    "live_title": snip.get("title", ""),
                }
        except Exception as e:
            print(f"  [FEEDBACK] Data API videos.list error: {e}")
    return out


def _analytics_query(token: str, params: dict) -> tuple[dict | None, str | None]:
    resp = requests.get(
        "https://youtubeanalytics.googleapis.com/v2/reports",
        headers={"Authorization": f"Bearer {token}"},
        params=params,
        timeout=25,
    )
    if not resp.ok:
        return None, f"HTTP {resp.status_code}: {resp.text[:250]}"
    return resp.json(), None


def _rows_to_dicts(payload: dict) -> list[dict]:
    cols = [c["name"] for c in payload.get("columnHeaders", [])]
    return [dict(zip(cols, row)) for row in payload.get("rows", [])]


def _fetch_bulk_analytics(
    token: str,
    video_ids: list[str],
    start_date: str,
    end_date: str,
) -> tuple[dict[str, dict], str | None]:
    """Queries YouTube Analytics API v2 in batches (<=200 videos per request)."""
    metrics = (
        "engagedViews,views,estimatedMinutesWatched,averageViewDuration,"
        "averageViewPercentage,likes,comments,shares,subscribersGained,subscribersLost"
    )
    result_map: dict[str, dict] = {}
    for i in range(0, len(video_ids), 150):
        batch = video_ids[i : i + 150]
        data, err = _analytics_query(
            token,
            {
                "ids": "channel==MINE",
                "startDate": start_date,
                "endDate": end_date,
                "dimensions": "video",
                "metrics": metrics,
                "filters": f"video=={','.join(batch)}",
                "maxResults": 200,
                "sort": "-views",
            },
        )
        if err and "engagedViews" in err:
            fallback_metrics = (
                "views,estimatedMinutesWatched,averageViewDuration,"
                "averageViewPercentage,likes,comments,shares,subscribersGained,subscribersLost"
            )
            data, err = _analytics_query(
                token,
                {
                    "ids": "channel==MINE",
                    "startDate": start_date,
                    "endDate": end_date,
                    "dimensions": "video",
                    "metrics": fallback_metrics,
                    "filters": f"video=={','.join(batch)}",
                    "maxResults": 200,
                    "sort": "-views",
                },
            )
        if err:
            return {}, err

        for row in _rows_to_dicts(data or {}):
            vid = str(row.get("video", ""))
            if vid:
                result_map[vid] = row
    return result_map, None


def _analyze_retention_curve(token: str, video_id: str, start_date: str, end_date: str) -> dict | None:
    """
    Fetches elapsedVideoTimeRatio curve for a single Short to pinpoint where viewers quit:
    opening hook cliff, mid-video slide, or late-ending drop.
    """
    data, err = _analytics_query(
        token,
        {
            "ids": "channel==MINE",
            "startDate": start_date,
            "endDate": end_date,
            "dimensions": "elapsedVideoTimeRatio",
            "metrics": "audienceWatchRatio,relativeRetentionPerformance",
            "filters": f"video=={video_id}",
        },
    )
    if err or not data or not data.get("rows"):
        return None

    points = sorted(_rows_to_dicts(data), key=lambda r: float(r.get("elapsedVideoTimeRatio", 0)))
    if len(points) < 5:
        return None

    def _ratio_at(target: float) -> float:
        closest = min(points, key=lambda r: abs(float(r["elapsedVideoTimeRatio"]) - target))
        return round(float(closest.get("audienceWatchRatio", 0.0)), 3)

    def _rel_at(target: float) -> float:
        closest = min(points, key=lambda r: abs(float(r["elapsedVideoTimeRatio"]) - target))
        return round(float(closest.get("relativeRetentionPerformance", 0.5)), 3)

    rel_vals = [float(p.get("relativeRetentionPerformance", 0.5)) for p in points]

    # Find steepest ~10% drop segment
    steepest_drop = 0.0
    steepest_pct = 0
    for idx in range(len(points)):
        t1 = float(points[idx]["elapsedVideoTimeRatio"])
        y1 = float(points[idx]["audienceWatchRatio"])
        later = [p for p in points[idx + 1 :] if 0.08 <= (float(p["elapsedVideoTimeRatio"]) - t1) <= 0.14]
        if not later:
            continue
        p2 = later[0]
        drop = y1 - float(p2["audienceWatchRatio"])
        if drop > steepest_drop:
            steepest_drop = drop
            steepest_pct = int(round(t1 * 100))

    return {
        "at_5pct": _ratio_at(0.05),
        "at_10pct": _ratio_at(0.10),
        "at_25pct": _ratio_at(0.25),
        "at_50pct": _ratio_at(0.50),
        "at_75pct": _ratio_at(0.75),
        "at_95pct": _ratio_at(0.95),
        "avg_relative_retention": round(sum(rel_vals) / len(rel_vals), 3),
        "early_relative_retention": _rel_at(0.10),
        "steepest_drop_start_pct": steepest_pct,
        "steepest_drop_magnitude_pct": round(steepest_drop * 100, 1),
    }


def _fetch_traffic_sources(token: str, video_id: str, start_date: str, end_date: str) -> dict:
    data, err = _analytics_query(
        token,
        {
            "ids": "channel==MINE",
            "startDate": start_date,
            "endDate": end_date,
            "dimensions": "insightTrafficSourceType",
            "metrics": "views",
            "filters": f"video=={video_id}",
            "sort": "-views",
        },
    )
    if err or not data:
        return {}
    rows = _rows_to_dicts(data)
    total = sum(int(r.get("views", 0)) for r in rows) or 1
    breakdown = {str(r["insightTrafficSourceType"]): int(r["views"]) for r in rows}
    shorts_views = breakdown.get("SHORTS", 0)
    return {
        "total_views": total if rows else 0,
        "shorts_feed_share_pct": round((shorts_views / total) * 100, 1) if rows else 0.0,
        "top_sources": dict(list(breakdown.items())[:4]),
    }


def compute_medians(records: list[dict]) -> dict:
    return {
        "views": _safe_median([r["views"] for r in records]),
        "engaged_views": _safe_median([r["engaged_views"] for r in records]),
        "engaged_ratio_pct": _safe_median([r["engaged_ratio_pct"] for r in records if r["engaged_ratio_pct"] is not None]),
        "avg_view_pct": _safe_median([r["avg_view_pct"] for r in records if r["avg_view_pct"] is not None]),
        "avg_view_sec": _safe_median([r["avg_view_sec"] for r in records if r["avg_view_sec"] is not None]),
        "engagement_rate_pct": _safe_median([r["engagement_rate_pct"] for r in records]),
        "subs_per_1k_engaged": _safe_median([r["subs_per_1k_engaged"] for r in records if r["subs_per_1k_engaged"] is not None]),
        "duration_sec": _safe_median([r["duration_sec"] for r in records if r["duration_sec"] is not None]),
    }


def diagnose_underperformer(record: dict, medians: dict) -> tuple[list[str], list[str], list[str]]:
    """
    Returns (codes, why_reasons, actionable_fixes) grounded strictly in this Short's
    actual metrics vs channel medians and retention curve checkpoints.
    """
    codes: list[str] = []
    reasons: list[str] = []
    fixes: list[str] = []

    views = record["views"]
    engaged = record["engaged_views"]
    engaged_ratio = record.get("engaged_ratio_pct")
    avg_view_pct = record.get("avg_view_pct")
    duration = record.get("duration_sec")
    eng_rate = record.get("engagement_rate_pct", 0.0)
    subs_per_1k = record.get("subs_per_1k_engaged")
    ret = record.get("retention") or {}
    traffic = record.get("traffic") or {}

    shorts_share = traffic.get("shorts_feed_share_pct")
    if views < 150 and (shorts_share is None or shorts_share < 40):
        codes.append("SHORTS_FEED_STALL")
        src_txt = f"Shorts feed share only {shorts_share}%" if shorts_share is not None else "tiny feed impressions"
        reasons.append(f"Distribution stalled early ({views} views; {src_txt}).")
        fixes.append("Tighten topic stakes & test stronger cold-open first frame + Hinglish hook in Scene 1.")

    med_eng_ratio = medians.get("engaged_ratio_pct", 0)
    if engaged_ratio is not None and views >= 20:
        if engaged_ratio < 50 or (med_eng_ratio > 0 and engaged_ratio < med_eng_ratio * 0.80):
            codes.append("LOW_STAY_RATIO")
            reasons.append(
                f"Low stay-past-hook proxy: {engaged_ratio}% engaged/views vs channel median {med_eng_ratio}% "
                f"(API proxy for Studio's Viewed vs. swiped away)."
            )
            fixes.append("Remove slow setup words from Scene 1; start mid-conflict in the first 1.5 seconds.")

    if ret:
        if ret["at_10pct"] < 0.65 or ret["early_relative_retention"] < 0.40:
            codes.append("OPENING_HOOK_CLIFF")
            reasons.append(
                f"Sharp opening cliff: only {int(ret['at_10pct'] * 100)}% still watching at 10% elapsed "
                f"(relative retention {ret['early_relative_retention']})."
            )
            fixes.append("Lead with visual shock + bold emotion in Scene 1 image/voiceover; avoid narrator greeting intros.")

        if ret["steepest_drop_magnitude_pct"] >= 18 and 15 <= ret["steepest_drop_start_pct"] <= 72:
            codes.append("MID_PACING_SLIDE")
            reasons.append(
                f"Steep mid-story drop: -{ret['steepest_drop_magnitude_pct']} pts starting around "
                f"{ret['steepest_drop_start_pct']}% of the video."
            )
            fixes.append("Cut filler exposition between Scenes 3-5; insert a dialogue conflict or micro-twist earlier.")

        if ret["at_95pct"] < 0.35 and ret["at_50pct"] >= 0.50:
            codes.append("WEAK_PAYOFF_DROP")
            reasons.append(
                f"Viewers held to midpoint ({int(ret['at_50pct'] * 100)}%) but left before ending "
                f"({int(ret['at_95pct'] * 100)}% at 95%)."
            )
            fixes.append("Deliver the twist 1 scene sooner and end straight on the punchline + short comment question.")

    med_pct = medians.get("avg_view_pct", 0)
    if avg_view_pct is not None:
        if avg_view_pct < 55 or (med_pct > 0 and avg_view_pct < med_pct * 0.80):
            if duration and duration >= 56:
                codes.append("TOO_LONG_LOW_COMPLETION")
                reasons.append(
                    f"Overlong Short ({duration}s) with weak completion ({avg_view_pct}% vs median {med_pct}%)."
                )
                fixes.append("Trim script from 10 to 7-8 tight scenes (target 32-48s total spoken duration).")
            elif "OPENING_HOOK_CLIFF" not in codes and "MID_PACING_SLIDE" not in codes:
                codes.append("LOW_COMPLETION")
                reasons.append(
                    f"Low completion rate: {avg_view_pct}% average viewed (median {med_pct}%, avg {record.get('avg_view_sec', 0)}s)."
                )
                fixes.append("Tighten sentence length (6-11 words/scene) and increase visual cut speed.")

    med_eng = medians.get("engagement_rate_pct", 0)
    if engaged >= 50 and (eng_rate < 1.5 or (med_eng > 0 and eng_rate < med_eng * 0.65)):
        codes.append("LOW_ENGAGEMENT")
        reasons.append(
            f"Weak engagement: {eng_rate}% (likes+comments+shares / engaged views) vs median {med_eng}%."
        )
        fixes.append("Make the final dilemma more polarizing and end with a binary comment question (e.g. 'Sahi tha ya galat?').")

    med_subs = medians.get("subs_per_1k_engaged", 0)
    if engaged >= 200 and subs_per_1k is not None and med_subs > 0 and subs_per_1k < med_subs * 0.5:
        codes.append("LOW_SUB_CONVERSION")
        reasons.append(
            f"Low subscriber conversion: {subs_per_1k} subs/1k engaged views vs median {med_subs}."
        )
        fixes.append("Double down on repeatable story formats and consistent channel tone so viewers want the next episode.")

    if _contains_devanagari(record.get("title", "")):
        codes.append("DEVANAGARI_TITLE")
        reasons.append("Older Devanagari title detected (less aligned with target Hinglish packaging).")
        fixes.append("Keep titles in crisp Roman Hinglish under 75 characters.")

    if not codes:
        codes.append("BELOW_MEDIAN_REACH")
        reasons.append(
            f"Underperformed channel median ({views} views / {engaged} engaged vs median {int(medians['views'])} views)."
        )
        fixes.append("Compare premise curiosity gap against top-performing Shorts and test a sharper Scene 1 opening.")

    return codes, reasons, list(dict.fromkeys(fixes))


def _call_llm_summary(summary_input: dict) -> dict | None:
    prompt = f"""
You are a YouTube Shorts retention analyst reviewing REAL performance data from the Indian Hindi storytelling channel "Kahani Duniya".

DATA (top performers, worst performers with diagnosed drop-off reasons, format leaderboard, and channel medians):
{json.dumps(summary_input, ensure_ascii=False, indent=2)}

Using ONLY the actual evidence above (do not invent stats), write concise, concrete rules to feed directly into the next video's script generator and topic evaluator.

Return ONLY valid JSON matching this exact schema:
{{
  "double_down_patterns": ["3-5 concrete patterns seen in top performers (formats, conflict types, pacing, length)"],
  "avoid_patterns": ["3-5 concrete mistakes causing worst performers to drop off"],
  "next_short_rules": ["5 direct imperative rules for scriptwriting/hooks in upcoming Shorts"],
  "recommended_duration_sec": [32, 48]
}}
"""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your_gemini_api_key_here":
        from google import genai
        from google.genai import types

        preferred = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        pool = [preferred] + [m for m in EVAL_MODEL_POOL if m != preferred]
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        for model_name in pool:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.35,
                    ),
                )
                clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip())
                return json.loads(clean)
            except Exception as e:
                if "404" in str(e) or "NOT_FOUND" in str(e):
                    continue
                time.sleep(2)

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
                        {"role": "system", "content": "Return ONLY valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 900,
                    "temperature": 0.3,
                },
                timeout=60,
            )
            if resp.ok:
                raw = resp.json()["result"]["response"]
                clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
                return json.loads(clean)
        except Exception:
            pass
    return None


def _send_telegram_digest(learnings: dict) -> None:
    tg_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    tg_chat = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not (tg_token and tg_chat):
        return

    med = learnings.get("medians", {})
    lines = [
        "Weekly Kahani Duniya Shorts Report",
        f"Source: {learnings['data_source']} | Analyzed: {learnings['mature_shorts_analyzed']} Shorts",
        f"Median views: {int(med.get('views', 0))} | Engaged: {int(med.get('engaged_views', 0))} | Avg%: {med.get('avg_view_pct', 0)}%",
        "",
        "Worst Shorts & Why:",
    ]
    for w in learnings.get("worst_shorts", [])[:3]:
        top_reason = (w.get("why_it_failed") or ["Below median"])[0]
        lines.append(f"- {w['title'][:45]} ({w['views']}v): {top_reason}")

    if learnings.get("next_short_rules"):
        lines.append("")
        lines.append("Next Week Fixes:")
        for rule in learnings["next_short_rules"][:3]:
            lines.append(f"- {rule}")

    msg = "\n".join(lines)[:3900]
    try:
        requests.post(
            f"https://api.telegram.org/bot{tg_token}/sendMessage",
            json={"chat_id": tg_chat, "text": msg},
            timeout=20,
        )
        print("  [FEEDBACK] Sent weekly digest to Telegram.")
    except Exception as e:
        print(f"  [FEEDBACK] Telegram digest failed: {e}")


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()

    completed = _load_completed_shorts(TOPICS_FILE)
    if not completed:
        print("[FEEDBACK] No completed Shorts with youtube_url found in topics.json.")
        return

    now = datetime.now(timezone.utc)
    cutoff_dt = now - timedelta(hours=48)
    mature = []
    for item in completed:
        try:
            pub_dt = datetime.fromisoformat(item["completed_at"].replace("Z", "+00:00"))
        except Exception:
            pub_dt = now - timedelta(days=7)
        if pub_dt <= cutoff_dt:
            item["age_days"] = max((now - pub_dt).total_seconds() / 86400.0, 1.0)
            mature.append(item)

    if not mature:
        print("[FEEDBACK] No Shorts older than 48h yet; skipping report.")
        return

    video_ids = [it["video_id"] for it in mature]
    end_date = (now - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (now - timedelta(days=30)).strftime("%Y-%m-%d")

    public_details = _fetch_public_video_details(video_ids)
    access_token, auth_err = _get_analytics_access_token()
    analytics_map: dict[str, dict] = {}
    data_source = "youtube_analytics_v2"

    if access_token:
        analytics_map, q_err = _fetch_bulk_analytics(access_token, video_ids, start_date, end_date)
        if q_err:
            print(f"  [FEEDBACK] YouTube Analytics API unavailable ({q_err}). Falling back to public Data API stats.")
            access_token = None
            data_source = "youtube_data_api_public_only"
    else:
        print(f"  [FEEDBACK] No yt-analytics.readonly token ({auth_err}). Falling back to public Data API stats.")
        data_source = "youtube_data_api_public_only"

    if data_source != "youtube_analytics_v2" and not public_details:
        print(
            "[FEEDBACK] Neither Analytics API nor YOUTUBE_API_KEY public stats available. "
            "Re-run scripts/get_youtube_token.py with yt-analytics.readonly scope or add YOUTUBE_API_KEY."
        )
        return

    records: list[dict[str, Any]] = []
    for item in mature:
        vid = item["video_id"]
        pub = public_details.get(vid, {})
        ana = analytics_map.get(vid, {})

        views = int(ana.get("views", pub.get("public_views", 0)))
        engaged = int(ana.get("engagedViews", views)) if data_source == "youtube_analytics_v2" else views
        likes = int(ana.get("likes", pub.get("public_likes", 0)))
        comments = int(ana.get("comments", pub.get("public_comments", 0)))
        shares = int(ana.get("shares", 0))
        subs_gained = int(ana.get("subscribersGained", 0)) if ana else None
        subs_lost = int(ana.get("subscribersLost", 0)) if ana else None

        avg_view_pct = round(float(ana["averageViewPercentage"]), 1) if "averageViewPercentage" in ana else None
        avg_view_sec = round(float(ana["averageViewDuration"]), 1) if "averageViewDuration" in ana else None
        engaged_ratio = (
            round((engaged / views) * 100, 1)
            if (views > 0 and data_source == "youtube_analytics_v2" and "engagedViews" in ana)
            else None
        )
        eng_denom = max(engaged, 1)
        eng_rate = round(((likes + comments + shares) / eng_denom) * 100, 2) if eng_denom > 0 else 0.0
        subs_per_1k = round((subs_gained / eng_denom) * 1000, 1) if (subs_gained is not None and engaged > 0) else None

        records.append({
            "video_id": vid,
            "youtube_url": item["youtube_url"],
            "format": item["format"],
            "topic": item["topic"],
            "title": pub.get("live_title") or item["title"],
            "age_days": round(item["age_days"], 1),
            "duration_sec": pub.get("duration_sec"),
            "virality_score": item.get("virality_score"),
            "hook_score": item.get("hook_score"),
            "hashtags": item.get("hashtags", []),
            "views": views,
            "engaged_views": engaged,
            "engaged_ratio_pct": engaged_ratio,
            "avg_view_pct": avg_view_pct,
            "avg_view_sec": avg_view_sec,
            "likes": likes,
            "comments": comments,
            "shares": shares,
            "engagement_rate_pct": eng_rate,
            "subscribers_gained": subs_gained,
            "subscribers_lost": subs_lost,
            "subs_per_1k_engaged": subs_per_1k,
        })

    medians = compute_medians(records)
    records.sort(key=lambda r: (r["engaged_views"], r["avg_view_pct"] or 0.0), reverse=True)

    n = len(records)
    band_size = max(1, min(5, n // 4 if n >= 8 else max(1, n // 3)))
    top_shorts = records[:band_size]
    worst_shorts = list(reversed(records[-band_size:]))

    if access_token:
        for rec in worst_shorts + top_shorts[:2]:
            ret = _analyze_retention_curve(access_token, rec["video_id"], start_date, end_date)
            if ret:
                rec["retention"] = ret
            tr = _fetch_traffic_sources(access_token, rec["video_id"], start_date, end_date)
            if tr:
                rec["traffic"] = tr
            time.sleep(0.25)

    for w in worst_shorts:
        codes, reasons, fixes = diagnose_underperformer(w, medians)
        w["diagnosis_codes"] = codes
        w["why_it_failed"] = reasons
        w["fix_for_next_short"] = fixes

    by_fmt: dict[str, list[dict]] = {}
    for r in records:
        by_fmt.setdefault(r["format"], []).append(r)
    format_leaderboard = []
    for fmt, items in by_fmt.items():
        format_leaderboard.append({
            "format": fmt,
            "count": len(items),
            "median_views": _safe_median([x["views"] for x in items]),
            "median_engaged_views": _safe_median([x["engaged_views"] for x in items]),
            "median_avg_view_pct": _safe_median([x["avg_view_pct"] for x in items if x["avg_view_pct"] is not None]),
            "median_engagement_rate_pct": _safe_median([x["engagement_rate_pct"] for x in items]),
        })
    format_leaderboard.sort(key=lambda x: x["median_engaged_views"], reverse=True)

    llm_summary = _call_llm_summary({
        "medians": medians,
        "format_leaderboard": format_leaderboard,
        "top_shorts": [
            {k: t.get(k) for k in ("format", "topic", "title", "duration_sec", "views", "engaged_views", "engaged_ratio_pct", "avg_view_pct", "engagement_rate_pct", "subs_per_1k_engaged", "retention")}
            for t in top_shorts
        ],
        "worst_shorts": [
            {k: w.get(k) for k in ("format", "topic", "title", "duration_sec", "views", "engaged_views", "engaged_ratio_pct", "avg_view_pct", "engagement_rate_pct", "subs_per_1k_engaged", "retention", "traffic", "diagnosis_codes", "why_it_failed")}
            for w in worst_shorts
        ],
    }) or {}

    all_fixes = []
    for w in worst_shorts:
        all_fixes.extend(w.get("fix_for_next_short", []))
    dedup_fixes = list(dict.fromkeys(all_fixes))[:6]

    learnings = {
        "updated_at": now.isoformat(),
        "window_days": 30,
        "data_source": data_source,
        "mature_shorts_analyzed": len(records),
        "medians": medians,
        "format_leaderboard": format_leaderboard,
        "top_shorts": top_shorts,
        "worst_shorts": worst_shorts,
        "double_down_patterns": llm_summary.get("double_down_patterns", []),
        "avoid_patterns": llm_summary.get("avoid_patterns", [r for w in worst_shorts for r in w.get("why_it_failed", [])][:5]),
        "next_short_rules": llm_summary.get("next_short_rules", dedup_fixes),
        "recommended_duration_sec": llm_summary.get("recommended_duration_sec", [32, 48]),
    }

    LEARNINGS_FILE.write_text(json.dumps(learnings, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[FEEDBACK] Saved {LEARNINGS_FILE} ({len(records)} Shorts, source: {data_source}).")
    print(f"  Medians: views={medians['views']}, engaged={medians['engaged_views']}, avg_view_pct={medians['avg_view_pct']}%")
    for w in worst_shorts:
        print(f"   - {w['title'][:50]} -> {', '.join(w['diagnosis_codes'])}: {w['why_it_failed'][0]}")

    _send_telegram_digest(learnings)


if __name__ == "__main__":
    main()