"""
Uploads rendered Short (.mp4) and metadata (script.json) to Cloudflare R2
(10 GB/month free tier, zero egress fees).
Skips gracefully if R2 credentials are not configured.
"""

import os
from pathlib import Path


def upload_to_r2(video_path: Path, script_path: Path, run_id: str) -> str | None:
    account_id = (os.getenv("R2_ACCOUNT_ID") or os.getenv("CF_ACCOUNT_ID") or "").strip()
    access_key = (os.getenv("R2_ACCESS_KEY_ID") or "").strip()
    secret_key = (os.getenv("R2_SECRET_ACCESS_KEY") or "").strip()
    bucket_name = (os.getenv("R2_BUCKET_NAME") or "hindi-shorts").strip()
    public_base = (os.getenv("R2_PUBLIC_URL") or "").strip().rstrip("/")

    if not (account_id and access_key and secret_key):
        print("  [R2] R2 credentials not set, skipping Cloudflare R2 upload.")
        return None

    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        print("  [R2] boto3 not installed. Run: pip install boto3")
        return None

    endpoint_url = f"https://{account_id}.r2.cloudflarestorage.com"
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )

    video_key = f"shorts/{run_id}/final_short.mp4"
    script_key = f"shorts/{run_id}/script.json"

    print(f"  [R2] Uploading {video_path.name} to bucket '{bucket_name}'...")
    s3.upload_file(
        str(video_path),
        bucket_name,
        video_key,
        ExtraArgs={"ContentType": "video/mp4"},
    )
    if script_path.exists():
        s3.upload_file(
            str(script_path),
            bucket_name,
            script_key,
            ExtraArgs={"ContentType": "application/json"},
        )

    if public_base:
        url = f"{public_base}/{video_key}"
    else:
        url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket_name, "Key": video_key},
            ExpiresIn=604800,  # 7 days
        )

    print(f"  [R2] Upload complete -> {url}")
    return url
