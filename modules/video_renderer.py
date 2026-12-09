"""
High-Retention FFmpeg Video Renderer:
- Verifies RTX 2050 NVENC with a real 0.1s probe encode before using it;
  auto-falls back to fast libx264 on CPU / GitHub Actions runners.
- Optional 2.5D foreground/background parallax using rembg + OpenCV inpainting
  (erases character from background layer so no ghosting occurs).
- Smooth 30fps zoompan camera motion (zoom-in, zoom-out, pan-left, pan-right).
- BGM mixing at 12% volume and burned Devanagari ASS subtitles.
"""

import os
import subprocess
from pathlib import Path
from PIL import Image, ImageFilter


def _has_nvenc() -> bool:
    if os.getenv("USE_NVENC", "true").lower() != "true":
        return False
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.returncode == 0
    except Exception:
        return False


def _run_ffmpeg(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_tail = "\n".join(res.stderr.strip().splitlines()[-4:])
        raise RuntimeError(f"FFmpeg exited with {res.returncode}:\n{err_tail}")


def _render_parallax_clip(image_path: Path, duration: float, out_clip: Path, encoder_args: list[str]) -> bool:
    """
    Extracts foreground character via rembg, inpaints the character out of the
    background layer so no duplicate ghost appears, and applies subtle 2.5D depth motion.
    """
    try:
        import cv2
        import numpy as np
        from rembg import remove
    except Exception as e:
        print(f"  [RENDER] Parallax dependency missing ({e}), falling back to zoompan.")
        return False

    fg_path = out_clip.with_suffix(".fg.png")
    bg_path = out_clip.with_suffix(".bg.png")
    try:
        orig = Image.open(image_path).convert("RGBA")
        fg = remove(orig)
        fg.save(fg_path)

        fg_np = np.array(fg)
        mask = (fg_np[:, :, 3] > 20).astype(np.uint8) * 255
        kernel = np.ones((25, 25), np.uint8)
        dilated_mask = cv2.dilate(mask, kernel, iterations=2)

        orig_bgr = cv2.cvtColor(np.array(orig.convert("RGB")), cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(orig_bgr, dilated_mask, 7, cv2.INPAINT_TELEA)
        bg = Image.fromarray(cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)).filter(
            ImageFilter.GaussianBlur(radius=1.5)
        )
        bg.save(bg_path)

        dur = max(duration, 0.1)
        filter_complex = (
            f"[0:v]scale=1160:2062,crop=1080:1920:'40*(1 - t/{dur:.3f})':71[bg];"
            f"[1:v]format=rgba,scale=1160:2062,crop=1080:1920:'40*(1 - t/{dur:.3f})':71[fg];"
            f"[bg][fg]overlay=x='18*(t/{dur:.3f})':y='-12*(t/{dur:.3f})':eval=frame:shortest=1,format=yuv420p[v]"
        )

        _run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-loop", "1", "-t", f"{dur:.3f}", "-i", str(bg_path),
                "-loop", "1", "-t", f"{dur:.3f}", "-i", str(fg_path),
                "-filter_complex", filter_complex,
                "-map", "[v]", "-r", "30", "-t", f"{dur:.3f}",
                *encoder_args,
                str(out_clip),
            ]
        )
        return True
    except Exception as e:
        print(f"  [RENDER] Parallax failed ({e}), falling back to smooth zoompan.")
        return False
    finally:
        fg_path.unlink(missing_ok=True)
        bg_path.unlink(missing_ok=True)


def _render_zoompan_clip(
    image_path: Path, duration: float, motion: str, out_clip: Path, encoder_args: list[str]
) -> None:
    fps = 30
    frames = max(int(duration * fps), 1)

    if motion == "zoom_out":
        zp = (
            f"zoompan=z='max(1.16-0.0014*on,1.0)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps={fps}"
        )
    elif motion == "pan_left":
        zp = (
            f"zoompan=z='1.12':"
            f"x='max((iw-iw/zoom)*(1-on/{frames}),0)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps={fps}"
        )
    elif motion == "pan_right":
        zp = (
            f"zoompan=z='1.12':"
            f"x='min((iw-iw/zoom)*(on/{frames}),iw-iw/zoom)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps={fps}"
        )
    else:  # zoom_in
        zp = (
            f"zoompan=z='min(1.0+0.0015*on,1.18)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps={fps}"
        )

    vf = f"scale=2160:3840,{zp},format=yuv420p"
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-loop", "1", "-t", f"{duration:.3f}", "-i", str(image_path),
            "-vf", vf,
            "-t", f"{duration:.3f}",
            *encoder_args,
            str(out_clip),
        ]
    )


def render_final_video(
    script_data: dict,
    scene_timings: list[dict],
    image_paths: list[Path],
    full_audio_path: Path,
    subtitles_path: Path,
    run_dir: Path,
    hook_video_path: Path | None = None,
) -> Path:
    use_nvenc = _has_nvenc()
    use_parallax = os.getenv("USE_PARALLAX", "false").lower() == "true"

    if use_nvenc:
        print("  [RENDER] Hardware acceleration verified: NVIDIA h264_nvenc")
        encoder_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p"]
    else:
        print("  [RENDER] Using fast CPU encoder: libx264 (veryfast)")
        encoder_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]

    clips_dir = run_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_paths = []
    for idx, (scene, timing, img_path) in enumerate(
        zip(script_data["scenes"], scene_timings, image_paths)
    ):
        sid = scene["scene_id"]
        dur = timing["duration"]
        clip_out = clips_dir / f"clip_{sid:02d}.mp4"
        motion = scene.get("camera_motion", "zoom_in")

        print(f"  [RENDER] Building Scene {sid:02d} ({dur:.2f}s, {motion})...")

        if idx == 0 and hook_video_path and hook_video_path.exists():
            _run_ffmpeg(
                [
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(hook_video_path),
                    "-t", f"{dur:.3f}",
                    "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p",
                    *encoder_args,
                    str(clip_out),
                ]
            )
            clip_paths.append(clip_out)
            continue

        if use_parallax and _render_parallax_clip(img_path, dur, clip_out, encoder_args):
            clip_paths.append(clip_out)
        else:
            _render_zoompan_clip(img_path, dur, motion, clip_out, encoder_args)
            clip_paths.append(clip_out)

    concat_vid_list = clips_dir / "clips.txt"
    concat_vid_list.write_text(
        "\n".join(f"file '{p.name}'" for p in clip_paths), encoding="utf-8"
    )
    merged_video = run_dir / "merged_silent.mp4"
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_vid_list),
            "-c", "copy",
            str(merged_video),
        ]
    )

    bgm_name = script_data.get("bgm_mood", "")
    bgm_path = Path("assets/bgm") / bgm_name
    if not bgm_path.exists() and bgm_name:
        alt_path = Path("assets/bgm") / bgm_name.replace("_", "-")
        if alt_path.exists():
            bgm_path = alt_path
    if not bgm_path.exists():
        mp3s = list(Path("assets/bgm").glob("*.mp3"))
        bgm_path = mp3s[0] if mp3s else None

    sub_rel = subtitles_path.as_posix()
    fonts_rel = Path("assets/fonts").as_posix()
    final_output = run_dir / "final_short.mp4"

    print("  [RENDER] Mixing Hindi audio, BGM, and burning Devanagari subtitles...")
    if bgm_path and bgm_path.exists():
        cmd = [
            "ffmpeg", "-y",
            "-i", str(merged_video),
            "-i", str(full_audio_path),
            "-stream_loop", "-1", "-i", str(bgm_path),
            "-filter_complex",
            (
                f"[0:v]ass='{sub_rel}':fontsdir='{fonts_rel}'[v];"
                f"[2:a]volume=0.12[bgm];"
                f"[1:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]"
            ),
            "-map", "[v]", "-map", "[a]",
            *encoder_args,
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(final_output),
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(merged_video),
            "-i", str(full_audio_path),
            "-vf", f"ass='{sub_rel}':fontsdir='{fonts_rel}'",
            "-map", "0:v", "-map", "1:a",
            *encoder_args,
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(final_output),
        ]

    _run_ffmpeg(cmd)
    return final_output
