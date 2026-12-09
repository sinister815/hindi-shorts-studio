"""
Uploads rendered 9:16 Hindi Short directly to YouTube via YouTube Data API v3
using an OAuth2 refresh token. Skips gracefully if YouTube credentials are unset.
"""

import os
from pathlib import Path


def upload_to_youtube(
    video_path: Path,
    script_data: dict,
    privacy_status: str | None = None,
) -> str | None:
    client_id = (os.getenv("YOUTUBE_CLIENT_ID") or "").strip()
    client_secret = (os.getenv("YOUTUBE_CLIENT_SECRET") or "").strip()
    refresh_token = (os.getenv("YOUTUBE_REFRESH_TOKEN") or "").strip()
    privacy = (privacy_status or os.getenv("YOUTUBE_PRIVACY") or "private").strip().lower()

    if privacy not in ("public", "unlisted", "private"):
        privacy = "private"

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

    raw_title = (script_data.get("title") or "Hindi Moral Story #shorts").strip()
    if "#shorts" not in raw_title.lower():
        raw_title = f"{raw_title} #shorts"
    title = raw_title[:100]

    description = (
        f"{script_data.get('description', '')}\n\n"
        "#shorts #hindistory #hindikahaniya #moralstory #youtubeshorts"
    ).strip()

    tags = list(dict.fromkeys((script_data.get("tags") or []) + ["shorts", "hindi story", "hindi kahaniya"]))[:25]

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

    print(f"  [YT] Uploading Short to YouTube (privacy: {privacy})...")
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response.get("id")
    yt_url = f"https://youtube.com/shorts/{video_id}"
    print(f"  [YT] Published ({privacy}) -> {yt_url}")
    return yt_url
