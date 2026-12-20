"""
Hindi Shorts Local & Cloud Automation Studio
Supports:
  - Interactive mode: python generate.py
  - Direct topic mode: python generate.py --format village_moral_3d --topic "..."
  - Unattended queue mode: python generate.py --auto-topic
  - Existing script mode: python generate.py --from-json sample_script.json
  - Resume interrupted run: python generate.py --run-dir output/run_YYYYMMDD_HHMMSS
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

from config.formats import FORMATS
from modules.topic_manager import pop_next_topic_with_meta, mark_topic_completed
from modules.script_generator import generate_story_script
from modules.virality_evaluator import optimize_script_metadata_and_hashtags
from modules.tts_engine import generate_audio_and_subtitles, _probe_duration
from modules.image_generator import generate_scene_images
from modules.i2v_hook import try_generate_i2v_hook
from modules.video_renderer import render_final_video
from modules.r2_uploader import upload_to_r2
from modules.youtube_uploader import upload_to_youtube
from modules.notifier import send_notifications


def interactive_prompt() -> tuple[str, str]:
    print("\n=== Hindi Shorts Local Studio ===")
    keys = list(FORMATS.keys())
    for i, k in enumerate(keys, 1):
        print(f"  {i}. [{k}] {FORMATS[k]['name']}")

    choice = input("\nSelect format number (default 1): ").strip() or "1"
    idx = max(0, min(len(keys) - 1, int(choice) - 1)) if choice.isdigit() else 0
    format_key = keys[idx]

    topic = input("Enter Hinglish/Hindi story topic: ").strip()
    if not topic:
        topic = "Garib kisan aur uski imaandari ka fal"
    return format_key, topic


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Hindi Shorts Local & Cloud Video Studio")
    parser.add_argument("--topic", type=str, help="Story topic")
    parser.add_argument("--format", type=str, default=None, choices=list(FORMATS.keys()), help="Story format template")
    parser.add_argument("--scenes", type=int, default=8, help="Number of scenes (default: 8 for tighter ~40-50s pacing)")
    parser.add_argument("--auto-topic", action="store_true", help="Pick highest-scoring topic from topics.json & auto-replenish")
    parser.add_argument("--from-json", type=str, help="Use an existing script JSON")
    parser.add_argument("--run-dir", type=str, help="Resume an existing run folder")
    parser.add_argument("--audio-only", action="store_true", help="Only generate Hindi audio + subtitles")
    parser.add_argument("--no-upload", action="store_true", help="Skip R2, YouTube, and Telegram/Discord uploads")
    parser.add_argument("--no-eval", action="store_true", help="Disable virality evaluator & hashtag optimizer")
    parser.add_argument("--youtube-privacy", type=str, default=None, choices=["private", "unlisted", "public"])
    args = parser.parse_args()

    use_eval = (not args.no_eval) and (os.getenv("ENABLE_VIRALITY_EVAL", "true").lower() == "true")
    selected_topic: str | None = None
    selected_format: str = args.format or "village_moral_3d"
    topic_meta: dict = {}

    # Step 1: Load or Generate Script
    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_id = run_dir.name
        script_out = run_dir / "script.json"
        if not script_out.exists():
            print(f"[ERROR] script.json not found in {run_dir}")
            sys.exit(1)
        script_data = json.loads(script_out.read_text(encoding="utf-8"))
        selected_format = script_data.get("format", selected_format)
        print(f"\n[1/6] Resuming existing run: {run_dir} ({len(script_data['scenes'])} scenes)")
    else:
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = Path("output") / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        if args.from_json:
            src = Path(args.from_json)
            if not src.exists():
                print(f"[ERROR] File not found: {src}")
                sys.exit(1)
            script_data = json.loads(src.read_text(encoding="utf-8"))
            selected_format = script_data.get("format", selected_format)
            print(f"\n[1/6] Loaded script from {src} ({len(script_data['scenes'])} scenes)")
        else:
            if args.auto_topic:
                selected_format, selected_topic, topic_meta = pop_next_topic_with_meta(
                    preferred_format=args.format,
                    use_evaluator=use_eval,
                )
                v_score = topic_meta.get("virality_score")
                score_tag = f" [score: {v_score}/100]" if v_score is not None else ""
                print(f"\n[1/6] Auto-picked topic [{selected_format}]{score_tag}: {selected_topic}")
            elif args.topic:
                selected_format = args.format or "village_moral_3d"
                selected_topic = args.topic
            else:
                selected_format, selected_topic = interactive_prompt()

            print(f"      Generating Hindi script ({selected_format}, {args.scenes} scenes)...")
            script_data = generate_story_script(
                topic=selected_topic,
                format_key=selected_format,
                num_scenes=args.scenes,
            )

            if topic_meta.get("virality_score") is not None:
                script_data["virality_score"] = topic_meta["virality_score"]
                script_data["score_breakdown"] = topic_meta.get("score_breakdown", {})

            if use_eval:
                print("      Evaluating Scene 1 hook & selecting focused Hinglish hashtags...")
                script_data = optimize_script_metadata_and_hashtags(
                    script_data,
                    recommended_hashtags=topic_meta.get("recommended_hashtags"),
                    yt_benchmarks=topic_meta.get("yt_benchmarks"),
                )

        script_out = run_dir / "script.json"
        script_out.write_text(json.dumps(script_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"      Title: {script_data.get('title')}")
    if script_data.get("virality_score") is not None:
        print(f"      Virality score: {script_data.get('virality_score')}/100 | Hook score: {script_data.get('hook_score', 'N/A')}/100")
    print(f"      Script path: {script_out}")

    # Step 2: Multi-Voice Hindi Audio & Devanagari Subtitles
    full_audio_path = run_dir / "full_audio.mp3"
    subtitles_path = run_dir / "subtitles.ass"

    if full_audio_path.exists() and subtitles_path.exists():
        print("\n[2/6] Found existing audio & subtitles! Skipping TTS...")
        scene_timings = []
        current_time = 0.0
        for scene in script_data["scenes"]:
            sid = scene["scene_id"]
            mp3_path = run_dir / "audio" / f"scene_{sid:02d}.mp3"
            dur = _probe_duration(mp3_path)
            scene_timings.append({
                "scene_id": sid,
                "audio_path": mp3_path,
                "start": current_time,
                "duration": dur,
            })
            current_time += dur
    else:
        print("\n[2/6] Generating multi-voice Hindi audio & Devanagari subtitles...")
        scene_timings, full_audio_path, subtitles_path = generate_audio_and_subtitles(script_data, run_dir)

    if args.audio_only:
        print(f"\n[DONE] Audio-only test complete! Listen here: {full_audio_path}")
        return

    # Step 3: Keyframe Generation (Cloudflare Workers AI Flux)
    print("\n[3/6] Generating consistent 9:16 keyframes via Cloudflare Workers AI...")
    image_paths = generate_scene_images(script_data, run_dir)

    hook_video = try_generate_i2v_hook(
        image_paths[0],
        script_data["scenes"][0]["image_prompt"],
        run_dir / "hook_i2v.mp4",
    )

    # Step 4: Render Final MP4
    print("\n[4/6] Rendering final 1080x1920 Hindi Short...")
    final_mp4 = render_final_video(
        script_data=script_data,
        scene_timings=scene_timings,
        image_paths=image_paths,
        full_audio_path=full_audio_path,
        subtitles_path=subtitles_path,
        run_dir=run_dir,
        hook_video_path=hook_video,
    )

    r2_url = None
    yt_url = None

    if not args.no_upload:
        # Step 5: Cloudflare R2 Upload (Optional)
        print("\n[5/6] Cloud Storage Sync (Cloudflare R2)...")
        r2_url = upload_to_r2(final_mp4, script_out, run_id)

        # Step 6: YouTube Shorts Auto-Upload & Mobile Notification (Optional)
        print("\n[6/6] Publishing & Notifications...")
        yt_url = upload_to_youtube(final_mp4, script_data, privacy_status=args.youtube_privacy)
        send_notifications(final_mp4, script_data, r2_url=r2_url, youtube_url=yt_url)
    else:
        print("\n[5/6 & 6/6] --no-upload set, skipping cloud uploads and notifications.")

    # Mark topic completed in topics.json if run used --auto-topic or --topic
    if selected_topic:
        mark_topic_completed(
            format_key=selected_format,
            topic=selected_topic,
            title=script_data.get("title", ""),
            r2_url=r2_url,
            youtube_url=yt_url,
            virality_score=script_data.get("virality_score"),
            hook_score=script_data.get("hook_score"),
            hashtags=script_data.get("hashtags"),
        )

    print(f"\n========================================")
    print(f"SUCCESS! Hindi Short pipeline complete:")
    print(f"  Video:   {final_mp4}")
    print(f"  Audio:   {full_audio_path}")
    print(f"  Script:  {script_out}")
    if script_data.get("virality_score") is not None:
        print(f"  Score:   {script_data.get('virality_score')}/100 (Hook: {script_data.get('hook_score', 'N/A')}/100)")
    if r2_url:
        print(f"  R2 URL:  {r2_url}")
    if yt_url:
        print(f"  YouTube: {yt_url}")
    print(f"========================================")


if __name__ == "__main__":
    main()