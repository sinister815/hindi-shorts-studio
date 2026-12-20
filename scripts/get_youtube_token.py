"""
One-Time Helper: Generates YOUTUBE_REFRESH_TOKEN for unattended YouTube Shorts uploads.

Usage:
  1. Download OAuth 2.0 Desktop Client JSON from Google Cloud Console -> save as client_secret.json
  2. Run: python scripts/get_youtube_token.py
  3. Sign in with your YouTube channel Google account in the browser
  4. Copy the printed YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, and YOUTUBE_REFRESH_TOKEN
     into .env and your GitHub Repository Secrets.
"""

import json
import sys
from pathlib import Path
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

def main():
    secret_files = sorted(Path(".").glob("client_secret*.json"))
    if not secret_files:
        print("[ERROR] No client_secret*.json found in project root.")
        print("Download OAuth 2.0 Desktop App credentials from Google Cloud Console first.")
        sys.exit(1)

    secret_path = secret_files[0]
    raw = json.loads(secret_path.read_text(encoding="utf-8"))
    creds_info = raw.get("installed") or raw.get("web") or {}

    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")

    print("\n====================================================")
    print("COPY THESE 3 VALUES INTO .env AND GITHUB SECRETS:")
    print("====================================================")
    print(f"YOUTUBE_CLIENT_ID={creds_info.get('client_id', '')}")
    print(f"YOUTUBE_CLIENT_SECRET={creds_info.get('client_secret', '')}")
    print(f"YOUTUBE_REFRESH_TOKEN={creds.refresh_token}")
    print("====================================================")


if __name__ == "__main__":
    main()
