"""
Virality Evaluator, Live Trend Hunter & Hashtag Optimizer for Hindi Shorts Studio.
- Zero paid APIs required (uses India Google Trends RSS + optional free YouTube Data API v3 key).
- Uses Gemini (v1beta) with model rotation and Cloudflare Workers AI (Llama 3.3 70B) fallback.
- Injects real weekly channel learnings (channel_learnings.json) into topic scoring and hook checks.
- Scores topics on a weighted 0-100 rubric computed in Python (hook, twist, comments, trend fit, novelty).
- Rewrites weak Scene 1 hooks (< 80/100) in clean Devanagari and picks 5 focused Hinglish hashtags.
"""

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from google import genai
from google.genai import types

from config.formats import FORMATS

EVAL_MODEL_POOL = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

FORMAT_BASE_HASHTAGS = {
    "village_moral_3d": ["#hindikahaniya", "#moralstory"],
    "family_drama_2d":  ["#hindikahaniya", "#familydrama"],
    "desi_horror_3d":   ["#horrorstory", "#hindikahaniya"],
    "mythology_epic":   ["#mythology", "#hindikahaniya"],
    "desi_comedy_2d":   ["#desicomedy", "#hindicomedy"],
}

FORMAT_SEARCH_QUERIES = {
    "village_moral_3d": "hindi moral story garib kisan shorts",
    "family_drama_2d":  "hindi family story saas bahu shorts",
    "desi_horror_3d":   "hindi horror story bhootiya kahani shorts",
    "mythology_epic":   "mahabharat ramayan facts hindi shorts",
    "desi_comedy_2d":   "indian comedy desi parents hindi shorts",
}

BANNED_SPAM_HASHTAGS = {
    "#viral", "#viralvideo", "#viralshorts", "#trending", "#trendingshort",
    "#fyp", "#foryou", "#foryoupage", "#explore", "#explorepage",
    "#subscribe", "#like", "#share", "#short", "#shorts", "#youtubeshorts",
    "#ytshorts", "#shortsvideo", "#shortsviral", "#video",
}

SCORE_WEIGHTS = {
    "hook_strength": 0.30,
    "emotional_twist_payoff": 0.25,
    "comment_debate_potential": 0.20,
    "trend_and_format_fit": 0.15,
    "novelty_vs_history": 0.10,
}


def _contains_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def _clamp_score(val) -> int:
    try:
        return int(round(max(0.0, min(100.0, float(val)))))
    except (TypeError, ValueError):
        return 50


def _extract_json(raw_text: str):
    clean = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip())
    clean = re.sub(r"\s*```$", "", clean)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", clean, flags=re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def _call_llm_json(prompt: str, temperature: float = 0.5, max_tokens: int = 2000):
    """Calls Gemini v1beta with model rotation, then falls back to Cloudflare Llama-3.3-70B / Qwen-2.5-72B."""
    api_key = os.getenv("GEMINI_API_KEY")
    last_err = None

    if api_key and api_key != "your_gemini_api_key_here":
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
                        temperature=temperature,
                    ),
                )
                return _extract_json(resp.text)
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    continue
                time.sleep(2)

    account_id = os.getenv("CF_ACCOUNT_ID")
    api_token = os.getenv("CF_API_TOKEN")
    if account_id and api_token:
        cf_models = [
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            "@cf/qwen/qwen2.5-72b-instruct",
        ]
        headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
        for cf_model in cf_models:
            try:
                url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{cf_model}"
                resp = requests.post(
                    url,
                    headers=headers,
                    json={
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a data-driven YouTube Shorts strategist. Return ONLY valid JSON.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                    timeout=90,
                )
                if not resp.ok:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
                return _extract_json(resp.json()["result"]["response"])
            except Exception as e:
                last_err = e

    raise RuntimeError(f"No LLM available for virality evaluation: {last_err}")


def load_channel_learnings_context(path: str = "channel_learnings.json") -> str:
    """
    Loads real weekly performance diagnostics from channel_learnings.json (if present)
    and returns a concise prompt block for the topic evaluator, hook gate, and script writer.
    """
    p = Path(path)
    if not p.exists():
        return ""
    try:
        learnings = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return ""

    lines = []
    lb = learnings.get("format_leaderboard") or []
    if lb:
        top_fmts = ", ".join(
            f"{x['format']} (med {int(x['median_engaged_views'])} engaged)" for x in lb[:3]
        )
        lines.append(f"Best-performing formats on Kahani Duniya: {top_fmts}.")
    if learnings.get("double_down_patterns"):
        lines.append("DOUBLE DOWN ON: " + " | ".join(learnings["double_down_patterns"][:4]))
    if learnings.get("avoid_patterns"):
        lines.append("AVOID (caused worst Shorts to fail): " + " | ".join(learnings["avoid_patterns"][:4]))
    if learnings.get("next_short_rules"):
        lines.append("RULES FOR NEXT SHORT: " + " | ".join(learnings["next_short_rules"][:5]))
    dur = learnings.get("recommended_duration_sec")
    if isinstance(dur, list) and len(dur) == 2:
        lines.append(f"TARGET SPOKEN DURATION: {dur[0]}-{dur[1]} seconds.")
    return "\n".join(lines)


def fetch_india_google_trends(limit: int = 10) -> list[dict]:
    """Fetches current trending searches in India from Google Trends RSS (no API key required)."""
    url = "https://trends.google.com/trending/rss?geo=IN"
    ht_ns = "{https://trends.google.com/trending/rss}"
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if not resp.ok:
            return []
        root = ET.fromstring(resp.content)
        trends = []
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            traffic = (item.findtext(f"{ht_ns}approx_traffic") or "").strip()
            if title:
                trends.append({"term": title, "approx_traffic": traffic})
            if len(trends) >= limit:
                break
        return trends
    except Exception as e:
        print(f"  [EVAL] Google Trends RSS warning: {e}")
        return []


def fetch_youtube_short_benchmarks(format_key: str | None = None, days_back: int = 7) -> dict:
    """
    Uses optional YOUTUBE_API_KEY (separate from youtube.upload OAuth scope) to pull
    recent high-velocity Hindi Shorts and real recurring hashtags.
    Uses 1 search.list call + 1 videos.list call per run.
    """
    yt_api_key = (os.getenv("YOUTUBE_API_KEY") or "").strip()
    if not yt_api_key:
        return {"videos": [], "trending_hashtags": [], "source": "disabled"}

    query = FORMAT_SEARCH_QUERIES.get(format_key, "hindi kahaniya moral story shorts")
    published_after = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        s_resp = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "q": query,
                "type": "video",
                "videoDuration": "short",
                "regionCode": "IN",
                "relevanceLanguage": "hi",
                "order": "viewCount",
                "publishedAfter": published_after,
                "maxResults": 20,
                "key": yt_api_key,
            },
            timeout=20,
        )
        if not s_resp.ok:
            print(f"  [EVAL] YouTube search.list skipped (HTTP {s_resp.status_code}).")
            return {"videos": [], "trending_hashtags": [], "source": "error"}

        video_ids = [
            item["id"]["videoId"]
            for item in s_resp.json().get("items", [])
            if item.get("id", {}).get("videoId")
        ]
        if not video_ids:
            return {"videos": [], "trending_hashtags": [], "source": "empty"}

        v_resp = requests.get(
            "https://www.googleapis.com/youtube/v3/videos",
            params={
                "part": "snippet,statistics",
                "id": ",".join(video_ids),
                "key": yt_api_key,
            },
            timeout=20,
        )
        if not v_resp.ok:
            return {"videos": [], "trending_hashtags": [], "source": "error"}

        now = datetime.now(timezone.utc)
        ranked = []
        hashtag_counts: dict[str, int] = {}

        for v in v_resp.json().get("items", []):
            snip = v.get("snippet", {})
            stats = v.get("statistics", {})
            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            comments = int(stats.get("commentCount", 0))
            pub_str = snip.get("publishedAt", "")
            try:
                pub_dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                hours_old = max((now - pub_dt).total_seconds() / 3600.0, 1.0)
            except Exception:
                hours_old = 24.0

            views_per_hour = views / hours_old
            eng_rate = (likes + comments) / max(views, 1)
            title = (snip.get("title") or "").strip()
            desc = (snip.get("description") or "").strip()

            ranked.append({
                "title": title[:100],
                "views": views,
                "views_per_hour": round(views_per_hour, 1),
                "engagement_rate": round(eng_rate * 100, 2),
            })

            for tag in re.findall(r"#[A-Za-z0-9]+", f"{title} {desc}"):
                tl = tag.lower()
                if tl not in BANNED_SPAM_HASHTAGS and 3 <= len(tl) <= 26:
                    hashtag_counts[tl] = hashtag_counts.get(tl, 0) + 1

        ranked.sort(key=lambda x: x["views_per_hour"], reverse=True)
        top_hashtags = [
            tag for tag, _ in sorted(hashtag_counts.items(), key=lambda kv: kv[1], reverse=True)
        ][:12]

        return {
            "videos": ranked[:8],
            "trending_hashtags": top_hashtags,
            "source": "youtube_api",
        }
    except Exception as e:
        print(f"  [EVAL] YouTube benchmark warning: {e}")
        return {"videos": [], "trending_hashtags": [], "source": "error"}


def compute_weighted_score(breakdown: dict) -> int:
    total = 0.0
    for key, weight in SCORE_WEIGHTS.items():
        total += _clamp_score(breakdown.get(key, 50)) * weight
    return int(round(total))


def clean_hashtags(raw_tags: list[str], format_key: str, max_count: int = 5) -> list[str]:
    """
    Returns up to `max_count` clean, unique, ASCII Hinglish hashtags with no spaces,
    no spammy generic tags (#viral, #fyp), and #shorts placed cleanly at the end.
    Stays well below YouTube's >60 over-tagging threshold.
    """
    cleaned = []
    seen = set()

    candidates = list(raw_tags or []) + FORMAT_BASE_HASHTAGS.get(format_key, ["#hindikahaniya"])
    for item in candidates:
        t = str(item or "").strip()
        if not t:
            continue
        if not t.startswith("#"):
            t = f"#{t}"
        t = re.sub(r"[^#A-Za-z0-9]", "", t)
        tl = t.lower()
        if len(tl) < 3 or len(tl) > 28 or tl in BANNED_SPAM_HASHTAGS or tl in seen:
            continue
        seen.add(tl)
        cleaned.append(tl)
        if len(cleaned) >= max_count - 1:
            break

    cleaned.append("#shorts")
    return cleaned[:max_count]


def strip_trailing_hashtags(text: str) -> str:
    """Removes trailing hashtag tokens/lines so curated hashtags aren't duplicated."""
    lines = (text or "").strip().splitlines()
    while lines and re.fullmatch(r"(?:\s*#[\w\u0900-\u097F]+)+\s*", lines[-1]):
        lines.pop()
    body = "\n".join(lines).strip()
    body = re.sub(r"(?:\s+#[\w\u0900-\u097F]+)+\s*$", "", body).strip()
    return body


def discover_and_score_topics(
    existing_topics: list[str],
    preferred_format: str | None = None,
    count: int = 12,
    trends: list[dict] | None = None,
    yt_benchmarks: dict | None = None,
) -> list[dict]:
    """Generates candidate Hinglish topics grounded in live trends & channel learnings, scores, and sorts desc."""
    allowed_formats = [preferred_format] if preferred_format in FORMATS else list(FORMATS.keys())
    trends = trends if trends is not None else fetch_india_google_trends(limit=10)
    yt_benchmarks = yt_benchmarks if yt_benchmarks is not None else fetch_youtube_short_benchmarks(preferred_format)

    trend_terms = [f"{t['term']} ({t['approx_traffic']})" for t in trends[:10]]
    yt_examples = [
        f"{v['title']} [{int(v['views_per_hour'])} views/hr, {v['engagement_rate']}% eng]"
        for v in yt_benchmarks.get("videos", [])[:6]
    ]
    live_hashtags = yt_benchmarks.get("trending_hashtags", [])[:10]
    learnings_ctx = load_channel_learnings_context()
    learnings_block = (
        f"\nREAL CHANNEL PERFORMANCE LEARNINGS (prioritize winners, avoid past failures):\n{learnings_ctx}\n"
        if learnings_ctx else ""
    )

    prompt = f"""
You are a viral Indian YouTube Shorts growth strategist for an adult/family Hindi storytelling channel (audience 18-45).
Generate {count} brand-new, high-retention story topic candidates balanced across: {allowed_formats}.

LIVE INDIA GOOGLE TRENDS (use only if naturally relatable to a story, do NOT force irrelevant news):
{json.dumps(trend_terms, ensure_ascii=False)}

HIGH-VELOCITY HINDI SHORTS RIGHT NOW (study patterns, tension & framing—do NOT copy verbatim):
{json.dumps(yt_examples, ensure_ascii=False)}

ALREADY USED TOPICS (do NOT repeat or closely paraphrase):
{json.dumps(existing_topics[-50:], ensure_ascii=False)}
{learnings_block}
For EACH candidate, score it strictly and honestly from 0 to 100 (most average ideas score 55-72; only strong scroll-stopping premises score 80+):
- hook_strength: Will the first 2 seconds stop swiping (targeting 70%+ Viewed vs Swiped Away)?
- emotional_twist_payoff: Strong karma/betrayal/goosebump/laugh payoff to sustain completion rate?
- comment_debate_potential: Natural dilemma or question that sparks comments?
- trend_and_format_fit: Fits {allowed_formats}, current Indian curiosity, and vivid visual keyframes?
- novelty_vs_history: Distinct from already used topics?

Rules:
- "topic" MUST be strictly in Hinglish (Roman English letters A-Z, NO Devanagari).
- "suggested_hook" MUST be 1 crisp curiosity-gap sentence in Hinglish (max 14 words).
- "recommended_hashtags": 4 focused, relevant ASCII Hinglish hashtags (NO #viral, #trending, #fyp, #shorts). Relevant live options if fitting: {json.dumps(live_hashtags)}.

Return ONLY a valid JSON array:
[
  {{
    "format": "village_moral_3d",
    "topic": "Garib chaiwale ne lauta diya 5 lakh ka bag, par seth ne kiya bada dhokha",
    "suggested_hook": "5 lakh dekh kar chaiwale ne jo kiya woh dekh kar seth ke hosh ud gaye",
    "recommended_hashtags": ["#hindikahaniya", "#moralstory", "#garibchaiwala", "#karma"],
    "scores": {{
      "hook_strength": 84,
      "emotional_twist_payoff": 80,
      "comment_debate_potential": 78,
      "trend_and_format_fit": 75,
      "novelty_vs_history": 82
    }},
    "reason": "Strong moral dilemma + reversal twist in 1 sentence"
  }}
]
"""

    raw_items = _call_llm_json(prompt, temperature=0.85, max_tokens=2800)
    if not isinstance(raw_items, list):
        return []

    seen = {t.lower().strip() for t in existing_topics}
    scored = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        fmt = item.get("format", preferred_format or "village_moral_3d")
        topic = str(item.get("topic") or "").strip()
        if fmt not in FORMATS or not topic or _contains_devanagari(topic) or topic.lower() in seen:
            continue
        seen.add(topic.lower())
        breakdown = item.get("scores") or {}
        score = compute_weighted_score(breakdown)
        scored.append({
            "format": fmt,
            "topic": topic,
            "virality_score": score,
            "score_breakdown": {k: _clamp_score(breakdown.get(k, 50)) for k in SCORE_WEIGHTS},
            "suggested_hook": str(item.get("suggested_hook") or "").strip(),
            "recommended_hashtags": clean_hashtags(item.get("recommended_hashtags") or [], fmt, max_count=5),
            "reason": str(item.get("reason") or "").strip(),
        })

    scored.sort(key=lambda x: x["virality_score"], reverse=True)
    return scored


def evaluate_pending_topics(
    pending_items: list[dict],
    completed_topics: list[str],
    trends: list[dict] | None = None,
    yt_benchmarks: dict | None = None,
) -> list[dict]:
    """Scores any unscored pending topics in topics.json and returns them sorted highest-first."""
    unscored = [item for item in pending_items if "virality_score" not in item]
    if not unscored:
        return sorted(pending_items, key=lambda x: x.get("virality_score", 0), reverse=True)

    trends = trends if trends is not None else fetch_india_google_trends(limit=10)
    yt_benchmarks = yt_benchmarks if yt_benchmarks is not None else fetch_youtube_short_benchmarks(None)
    trend_terms = [f"{t['term']} ({t['approx_traffic']})" for t in trends[:10]]
    live_hashtags = yt_benchmarks.get("trending_hashtags", [])[:10]
    learnings_ctx = load_channel_learnings_context()
    learnings_block = (
        f"\nREAL CHANNEL PERFORMANCE LEARNINGS:\n{learnings_ctx}\n"
        if learnings_ctx else ""
    )

    compact = [{"index": i, "format": it["format"], "topic": it["topic"]} for i, it in enumerate(unscored)]
    prompt = f"""
Evaluate these Indian Hindi YouTube Shorts topic ideas strictly from 0 to 100 (average ideas score 55-72; only strong hooks/twists score 80+).

CANDIDATES:
{json.dumps(compact, ensure_ascii=False)}

LIVE INDIA TRENDS (context only):
{json.dumps(trend_terms, ensure_ascii=False)}

RECENTLY COMPLETED TOPICS (penalize novelty if repetitive):
{json.dumps(completed_topics[-30:], ensure_ascii=False)}
{learnings_block}
Return ONLY a valid JSON array matching each "index":
[
  {{
    "index": 0,
    "scores": {{
      "hook_strength": 76,
      "emotional_twist_payoff": 74,
      "comment_debate_potential": 70,
      "trend_and_format_fit": 72,
      "novelty_vs_history": 80
    }},
    "recommended_hashtags": ["#hindikahaniya", "#moralstory", "#topicword", "#twist"],
    "reason": "Brief 1-sentence justification"
  }}
]
(Hashtags must be ASCII Hinglish, NO #viral/#trending/#fyp/#shorts. Live options if relevant: {json.dumps(live_hashtags)}.)
"""
    try:
        results = _call_llm_json(prompt, temperature=0.35, max_tokens=1800)
        if isinstance(results, list):
            by_idx = {}
            for r in results:
                if isinstance(r, dict) and "index" in r:
                    try:
                        by_idx[int(r["index"])] = r
                    except (TypeError, ValueError):
                        continue

            for i, item in enumerate(unscored):
                ev = by_idx.get(i)
                if not ev:
                    continue
                breakdown = ev.get("scores") or {}
                item["virality_score"] = compute_weighted_score(breakdown)
                item["score_breakdown"] = {k: _clamp_score(breakdown.get(k, 50)) for k in SCORE_WEIGHTS}
                item["recommended_hashtags"] = clean_hashtags(ev.get("recommended_hashtags") or [], item["format"], max_count=5)
                item["reason"] = str(ev.get("reason") or "").strip()
    except Exception as e:
        print(f"  [EVAL] Pending topic scoring warning: {e}")

    return sorted(pending_items, key=lambda x: x.get("virality_score", 0), reverse=True)


def optimize_script_metadata_and_hashtags(
    script_data: dict,
    recommended_hashtags: list[str] | None = None,
    yt_benchmarks: dict | None = None,
) -> dict:
    """
    Post-script quality gate:
    1. Scores Scene 1's 2-second hook and rewrites it if score < 80 (strictly Devanagari).
    2. Generates 4 topic-specific + niche Hinglish hashtags (+ #shorts = 5 total) and
       cleanly appends them to description without duplicating or stuffing.
    3. Enriches hidden `tags` list for YouTube Search / misspelling coverage.
    """
    format_key = script_data.get("format", "village_moral_3d")
    scenes = script_data.get("scenes") or []
    scene1_text = scenes[0].get("hindi_text", "") if scenes else ""
    yt_benchmarks = yt_benchmarks or {}
    live_hashtags = yt_benchmarks.get("trending_hashtags", [])[:10]
    learnings_ctx = load_channel_learnings_context()
    learnings_block = (
        f"\nREAL CHANNEL PERFORMANCE LEARNINGS (apply when grading/rewriting Scene 1 hook):\n{learnings_ctx}\n"
        if learnings_ctx else ""
    )

    prompt = f"""
You are a YouTube Shorts retention & metadata optimizer for an Indian Hindi storytelling channel.

TITLE (Hinglish): {script_data.get('title', '')}
DESCRIPTION (Hinglish): {script_data.get('description', '')}
FORMAT: {format_key}
SCENE 1 HOOK (Devanagari): {scene1_text}
LIVE WINNING HASHTAGS (use only if directly relevant to this exact story): {json.dumps(live_hashtags)}
PRE-SUGGESTED HASHTAGS: {json.dumps(recommended_hashtags or [])}
{learnings_block}
Tasks:
1. Score Scene 1 hook from 0 to 100 for stopping a viewer from swiping in the first 1.5 seconds (immediate curiosity, conflict, or high stakes with zero fluff intro).
2. If hook_score < 80, write "improved_hook_hindi" in clean spoken Devanagari (8 to 12 words max, gripping Cold Open). Otherwise return "".
3. Select 4 hyper-relevant ASCII Hinglish hashtags (NO #viral, #trending, #fyp, #shorts, NO underscores, NO spaces):
   - 1 broad category tag (e.g. #hindikahaniya)
   - 1 sub-niche/format tag (e.g. #moralstory, #familydrama, #horrorstory, #mythology, #desicomedy)
   - 2 story-specific keywords from this exact story
4. Provide 6-10 short search keyword tags (plain words, no #, e.g. "hindi moral story", "garib kisan kahani").

Return ONLY valid JSON:
{{
  "hook_score": 74,
  "improved_hook_hindi": "...",
  "hashtags": ["#hindikahaniya", "#moralstory", "#sonekathaila", "#kisanstory"],
  "search_tags": ["hindi story", "hindi kahaniya", "moral story in hindi", "emotional short story"]
}}
"""
    try:
        res = _call_llm_json(prompt, temperature=0.35, max_tokens=700)
        hook_score = _clamp_score(res.get("hook_score", 70))
        improved = str(res.get("improved_hook_hindi") or "").strip()

        if scenes and hook_score < 80 and improved and _contains_devanagari(improved):
            print(f"  [EVAL] Scene 1 hook scored {hook_score}/100 -> upgraded to sharper Devanagari hook.")
            scenes[0]["hindi_text"] = improved
            script_data["hook_score"] = hook_score
            script_data["hook_upgraded"] = True
        else:
            print(f"  [EVAL] Scene 1 hook scored {hook_score}/100 (kept original).")
            script_data["hook_score"] = hook_score
            script_data["hook_upgraded"] = False

        merged_candidates = list(res.get("hashtags") or []) + list(recommended_hashtags or [])
        final_hashtags = clean_hashtags(merged_candidates, format_key, max_count=5)
        script_data["hashtags"] = final_hashtags

        clean_desc_body = strip_trailing_hashtags(script_data.get("description", ""))
        hashtag_line = " ".join(final_hashtags)
        script_data["description"] = f"{clean_desc_body}\n\n{hashtag_line}".strip() if clean_desc_body else hashtag_line

        dedup_tags = []
        seen_tags = set()
        for raw in list(script_data.get("tags") or []) + list(res.get("search_tags") or []):
            t = str(raw or "").strip().lstrip("#")
            if t and t.lower() not in seen_tags:
                seen_tags.add(t.lower())
                dedup_tags.append(t)
        script_data["tags"] = dedup_tags[:20]

        print(f"  [EVAL] Final hashtags ({len(final_hashtags)}): {hashtag_line}")
    except Exception as e:
        print(f"  [EVAL] Metadata/hashtag optimization warning: {e}")
        fallback_tags = clean_hashtags(recommended_hashtags or [], format_key, max_count=5)
        script_data["hashtags"] = fallback_tags
        clean_desc_body = strip_trailing_hashtags(script_data.get("description", ""))
        script_data["description"] = f"{clean_desc_body}\n\n{' '.join(fallback_tags)}".strip()

    return script_data