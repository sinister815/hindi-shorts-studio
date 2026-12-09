"""
Generates consistent 9:16 keyframes using Cloudflare Workers AI (Free Tier: 10,000 Neurons/day).
"""

import base64
import os
import time
from io import BytesIO
from pathlib import Path
import requests
from PIL import Image
from config.formats import FORMATS


def generate_scene_images(script_data: dict, run_dir: Path) -> list[Path]:
    account_id = os.getenv("CF_ACCOUNT_ID")
    api_token = os.getenv("CF_API_TOKEN")
    model = os.getenv("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")

    if not account_id or not api_token or "your_cloudflare" in account_id:
        raise ValueError("CF_ACCOUNT_ID or CF_API_TOKEN is missing in .env file.")

    fmt = FORMATS.get(script_data.get("format", "village_moral_3d"), FORMATS["village_moral_3d"])
    character_bible = script_data.get("character_bible", "")
    art_style = fmt["art_style"]

    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }

    image_paths = []
    for scene in script_data["scenes"]:
        sid = scene["scene_id"]
        out_path = img_dir / f"scene_{sid:02d}.png"

        if out_path.exists() and out_path.stat().st_size > 1000:
            print(f"  [IMG] Scene {sid:02d} already exists, reusing.")
            image_paths.append(out_path)
            continue

        shot = scene.get("shot_type", "medium")
        full_prompt = (
            f"{shot} vertical portrait shot, subject centered in frame. "
            f"{scene['image_prompt']}. "
            f"Characters: {character_bible}. "
            f"Style: {art_style}."
        )

        # flux-1-schnell on Cloudflare Workers AI expects 'prompt' and 'steps' (1-8)
        payload = {
            "prompt": full_prompt,
            "steps": 4,
        }

        print(f"  [IMG] Generating Scene {sid:02d} via Cloudflare Flux...")
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=90)
                if not resp.ok:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

                content_type = resp.headers.get("Content-Type", "")
                if "application/json" in content_type:
                    body = resp.json()
                    img_b64 = body["result"]["image"]
                    img_bytes = base64.b64decode(img_b64)
                else:
                    img_bytes = resp.content

                img = Image.open(BytesIO(img_bytes)).convert("RGB")

                # Center-crop 1:1 square image to 9:16 portrait ratio before resizing
                target_ratio = 9 / 16
                w, h = img.size
                if w / h > target_ratio:
                    new_w = int(h * target_ratio)
                    left = (w - new_w) // 2
                    img = img.crop((left, 0, left + new_w, h))

                img = img.resize((1080, 1920), Image.Resampling.LANCZOS)
                img.save(out_path, format="PNG")
                image_paths.append(out_path)
                break
            except Exception as e:
                print(f"  [IMG] Attempt {attempt + 1} failed for Scene {sid:02d}: {e}")
                if attempt == 2:
                    raise
                time.sleep(3)

    return image_paths
