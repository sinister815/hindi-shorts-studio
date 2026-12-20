"""
Sends the rendered Hindi Short preview + metadata + R2/YouTube links
to Telegram and/or Discord so you can verify or share from your phone.
"""

import os
from pathlib import Path
import requests


def send_notifications(
    video_path: Path,
    script_data: dict,
    r2_url: str | None = None,
    youtube_url: str | None = None,
) -> None:
    tg_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    tg_chat = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    discord_webhook = (os.getenv("DISCORD_WEBHOOK_URL") or "").strip()

    title = script_data.get("title", "New Hindi Short")
    desc = script_data.get("description", "")
    lines = [
        f"🎬 *{title}*",
        f"{desc}",
    ]
    if script_data.get("virality_score") is not None:
        lines.append(
            f"Score: {script_data['virality_score']}/100 | Hook: {script_data.get('hook_score', 'N/A')}/100"
        )
    if r2_url:
        lines.append(f"☁️ R2 Video: {r2_url}")
    if youtube_url:
        lines.append(f"▶️ YouTube: {youtube_url}")
    caption = "\n".join(lines)[:1000]

    # 1. Telegram Bot Notification
    if tg_token and tg_chat:
        try:
            size_mb = video_path.stat().st_size / (1024 * 1024)
            if size_mb < 48:
                url = f"https://api.telegram.org/bot{tg_token}/sendVideo"
                with open(video_path, "rb") as vf:
                    resp = requests.post(
                        url,
                        data={"chat_id": tg_chat, "caption": caption, "parse_mode": "Markdown"},
                        files={"video": (video_path.name, vf, "video/mp4")},
                        timeout=120,
                    )
                resp.raise_for_status()
            else:
                url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
                resp = requests.post(
                    url,
                    json={"chat_id": tg_chat, "text": caption, "parse_mode": "Markdown"},
                    timeout=30,
                )
                resp.raise_for_status()
            print("  [NOTIFY] Sent preview to Telegram.")
        except Exception as e:
            print(f"  [NOTIFY] Telegram notification failed: {e}")

    # 2. Discord Webhook Notification
    if discord_webhook:
        try:
            size_mb = video_path.stat().st_size / (1024 * 1024)
            msg = caption.replace("*", "**")
            if size_mb < 24:
                with open(video_path, "rb") as vf:
                    resp = requests.post(
                        discord_webhook,
                        data={"content": msg},
                        files={"file": (video_path.name, vf, "video/mp4")},
                        timeout=120,
                    )
                resp.raise_for_status()
            else:
                resp = requests.post(discord_webhook, json={"content": msg}, timeout=30)
                resp.raise_for_status()
            print("  [NOTIFY] Sent preview to Discord.")
        except Exception as e:
            print(f"  [NOTIFY] Discord notification failed: {e}")
