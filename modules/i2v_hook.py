"""
Animates Scene 1 (the 3-second Hook) using Hugging Face ZeroGPU Image-to-Video Spaces.
- Checks Space runtime status first (skips PAUSED / RUNTIME_ERROR / 404 Spaces).
- Downscales 1080x1920 input to 480x832 (9:16 multiples of 32) for fast ZeroGPU inference.
- Auto-discovers Gradio I2V endpoints and enforces queue-rank + hard-timeout protection.
"""

import os
import shutil
import time
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from PIL import Image


def _is_space_running(space_id: str, hf_token: str | None) -> tuple[bool, str]:
    try:
        from huggingface_hub import HfApi
        info = HfApi(token=hf_token).space_info(space_id)
        stage = getattr(info.runtime, "stage", "UNKNOWN")
        return stage in ("RUNNING", "RUNNING_BUILDING"), stage
    except Exception as e:
        return False, str(e)


def _prepare_480x832_image(image_path: Path, tmp_path: Path) -> Path:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((480, 832), Image.Resampling.LANCZOS)
    img.save(tmp_path, format="PNG")
    return tmp_path


def _find_i2v_endpoints(client) -> list[tuple[str, str | int, dict]]:
    api_info = client.view_api(return_format="dict", print_info=False)
    raw_endpoints = [
        ("api_name", name, spec)
        for name, spec in api_info.get("named_endpoints", {}).items()
    ] + [
        ("fn_index", int(idx), spec)
        for idx, spec in api_info.get("unnamed_endpoints", {}).items()
    ]

    matches = []
    for call_type, target, spec in raw_endpoints:
        if isinstance(target, str) and any(
            k in target.lower() for k in ("handle_image", "queue", "status")
        ):
            continue

        params = spec.get("parameters", [])
        if any((p.get("parameter_name") or "").lower() == "last_image" for p in params):
            continue

        img_param = None
        prompt_param = None

        for p in params:
            pname = (p.get("parameter_name") or "").lower()
            comp = (p.get("component") or "").lower()
            ptype = str(p.get("python_type", "")).lower()

            if not img_param and (comp in ("image", "file") or "filepath" in ptype or "image" in pname):
                img_param = p.get("parameter_name")
            elif not prompt_param and comp in ("textbox", "text") and (
                "prompt" in pname or "neg" not in pname
            ):
                prompt_param = p.get("parameter_name")

        if img_param and prompt_param:
            matches.append((call_type, target, {"img": img_param, "prompt": prompt_param, "params": params}))

    return matches


def _submit_with_queue_guard(
    client,
    call_type: str,
    target: str | int,
    ep_meta: dict,
    resized_img: Path,
    motion_prompt: str,
    max_queue_rank: int,
    timeout_sec: int,
):
    from gradio_client import handle_file

    kwargs = {
        ep_meta["img"]: handle_file(str(resized_img)),
        ep_meta["prompt"]: motion_prompt,
    }

    for p in ep_meta["params"]:
        pname = p.get("parameter_name")
        if not pname or pname in kwargs:
            continue
        low = pname.lower()
        if low == "height":
            kwargs[pname] = 832
        elif low == "width":
            kwargs[pname] = 480
        elif "duration" in low:
            kwargs[pname] = 3
        elif low == "steps" or "inference_steps" in low:
            kwargs[pname] = 4
        elif not p.get("parameter_has_default", True):
            if "neg" in low:
                kwargs[pname] = "blurry, distorted, low quality, static, watermark, text"
            elif "int" in str(p.get("python_type", "")).lower():
                kwargs[pname] = 4

    print(f"  [I2V] Submitting 480x832 clip to '{target}' (max queue: {max_queue_rank}, timeout: {timeout_sec}s)...")
    if call_type == "api_name":
        job = client.submit(**kwargs, api_name=target)
    else:
        job = client.submit(**kwargs, fn_index=target)

    time.sleep(2.0)
    try:
        status = job.status()
        rank = getattr(status, "rank", None)
        eta = getattr(status, "eta", None)
        if rank is not None:
            print(f"  [I2V] Queue position: {rank}" + (f" (ETA: {eta:.0f}s)" if eta else ""))
            if rank > max_queue_rank:
                job.cancel()
                raise RuntimeError(f"Queue too long (rank {rank} > max {max_queue_rank})")
    except RuntimeError:
        raise
    except Exception:
        pass

    try:
        return job.result(timeout=timeout_sec)
    except (TimeoutError, FuturesTimeoutError):
        try:
            job.cancel()
        except Exception:
            pass
        raise RuntimeError(f"Timed out after {timeout_sec}s waiting for ZeroGPU")


def try_generate_i2v_hook(image_path: Path, prompt: str, out_mp4: Path) -> Path | None:
    if os.getenv("USE_HF_HOOK", "false").lower() != "true":
        return None

    try:
        from gradio_client import Client
    except ImportError:
        print("  [I2V] gradio_client not installed. Run: pip install -U gradio_client")
        return None

    raw_spaces = os.getenv(
        "HF_I2V_SPACES",
        os.getenv("HF_I2V_SPACE", "amisima/Wan_2.2_I2V_Studio,ChopperBlu/wan22-i2v"),
    )
    spaces = [s.strip() for s in raw_spaces.split(",") if s.strip()]
    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    max_queue_rank = int(os.getenv("HF_MAX_QUEUE", "3"))
    timeout_sec = int(os.getenv("HF_I2V_TIMEOUT", "90"))

    motion_prompt = (
        f"{prompt}, smooth natural character movement, expressive facial reaction, subtle camera push in"
    )

    tmp_resized = out_mp4.with_name("_tmp_hf_480x832.png")
    try:
        _prepare_480x832_image(image_path, tmp_resized)

        for space_id in spaces:
            running, stage = _is_space_running(space_id, hf_token)
            if not running:
                print(f"  [I2V] Skipping {space_id} (status: {stage})")
                continue

            print(f"  [I2V] Connecting to Hugging Face ZeroGPU ({space_id})...")
            try:
                client = Client(space_id, token=hf_token)
                endpoints = _find_i2v_endpoints(client)
                if not endpoints:
                    print(f"  [I2V] No I2V endpoint found on {space_id}, trying next Space...")
                    continue

                for call_type, target, ep_meta in endpoints:
                    try:
                        result = _submit_with_queue_guard(
                            client,
                            call_type,
                            target,
                            ep_meta,
                            tmp_resized,
                            motion_prompt,
                            max_queue_rank,
                            timeout_sec,
                        )
                        video_file = result[0] if isinstance(result, (list, tuple)) else result
                        if isinstance(video_file, dict) and "video" in video_file:
                            video_file = video_file["video"]

                        if video_file and Path(video_file).exists():
                            shutil.copy(video_file, out_mp4)
                            print(f"  [I2V] Success! Real AI hook clip saved to {out_mp4}")
                            return out_mp4
                    except Exception as ep_err:
                        print(f"  [I2V] Endpoint '{target}' skipped ({type(ep_err).__name__}: {ep_err})")

            except Exception as e:
                print(f"  [I2V] {space_id} failed ({type(e).__name__}: {e})")

        print("  [I2V] All HF Spaces busy/unavailable. Falling back to local 2.5D motion for Scene 1.")
        return None
    finally:
        tmp_resized.unlink(missing_ok=True)
