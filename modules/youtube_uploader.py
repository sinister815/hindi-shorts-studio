"""
Uploads rendered 9:16 Hindi Short directly to YouTube via YouTube Data API v3
using an OAuth2 refresh token. Includes retry backoff, curated Hinglish hashtag
support, and strict 500-char hidden tags capping.
"""

import os
import re
import time
from pathlib import Path


def _cap_youtube_tags(raw_tags: list[str], max_chars: int = 450) -> list[str]:
    selected = []
    total = 0
    seen = set()
    for t in raw_tags:
        clean = re.sub(r"\s+", " ", str(t or "").strip().lstrip("#"))
        if not clean or clean.lower() in seen:
            continue
        cost = len(clean) + (2 if " " in clean else 0) + (1 if selected else 0)
        if total + cost > max_chars:
            continue
        selected.append(clean)
        seen.add(clean.lower())
        total += cost
    return selected


def upload_to_youtube(
    video_path: Path,
    script_data: dict,
    privacy_status: str | None = None,
) -> str | None:
    client_id = (os.getenv("YOUTUBE_CLIENT_ID") or "").strip()
    client_secret = (os.getenv("YOUTUBE_CLIENT_SECRET") or "").strip()
    refresh_token = (os.getenv("YOUTUBE_REFRESH_TOKEN") or "").strip()
    privacy = (privacy_status or os.getenv("YOUTUBE_PRIVACY") or "public").strip().lower()

    if privacy not in ("public", "unlisted", "private"):
        privacy = "public"

    if not (client_id and client_secret and refresh_token):
        print("  [YT] YouTube OAuth credentials not set, skipping YouTube upload.")
        return None

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError:
        print("  [YT] google-api-python-client not installed. Run: pip install -r requirements.txt")
        return None

    raw_title = (script_data.get("title") or "Hindi Moral Story #shorts").strip()
    if "#shorts" not in raw_title.lower():
        raw_title = f"{raw_title[:92].rstrip()} #shorts"
    elif len(raw_title) > 100:
        clean_title = re.sub(r"\s*#shorts\b", "", raw_title, flags=re.IGNORECASE).strip()
        raw_title = f"{clean_title[:92].rstrip()} #shorts"
    title = raw_title

    raw_desc = (script_data.get("description") or "").strip()
    if script_data.get("hashtags"):
        description = raw_desc
    else:
        description = f"{raw_desc}\n\n#hindikahaniya #moralstory #hindistory #shorts".strip()

    tags = _cap_youtube_tags(
        (script_data.get("tags") or []) + ["shorts", "hindi story", "hindi kahaniya"],
        max_chars=450,
    )

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": "24",  # Entertainment
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    last_err = None
    for attempt in range(1, 4):
        try:
            creds = Credentials(
                token=None,
                refresh_token=refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=client_id,
                client_secret=client_secret,
                scopes=["https://www.googleapis.com/auth/youtube.upload"],
            )
            creds.refresh(Request())

            youtube = build("youtube", "v3", credentials=creds)
            print(f"  [YT] Uploading Short to YouTube (privacy: {privacy}, attempt {attempt}/3)...")
            media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
            request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

            response = None
            while response is None:
                _, response = request.next_chunk()

            video_id = response.get("id")
            yt_url = f"https://youtube.com/shorts/{video_id}"
            print(f"  [YT] Published ({privacy}) -> {yt_url}")
            return yt_url

        except Exception as e:
            last_err = e
            print(f"  [YT] Upload attempt {attempt}/3 failed: {e}")
            if "invalid_grant" in str(e).lower():
                raise RuntimeError(
                    "YouTube OAuth refresh token expired (invalid_grant). "
                    "Publish your OAuth app in Google Cloud Console -> Audience and regenerate YOUTUBE_REFRESH_TOKEN."
                ) from e
            if attempt < 3:
                time.sleep(5 * attempt)

    raise RuntimeError(f"YouTube upload failed after 3 attempts: {last_err}")