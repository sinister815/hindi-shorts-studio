# Hindi Shorts Local & Cloud Automation Studio

A **$0/month** end-to-end automated pipeline that generates, renders, stores, notifies, and optionally publishes high-retention **1080x1920 Hindi YouTube Shorts** across 5 Indian storytelling formats (`village_moral_3d`, `family_drama_2d`, `desi_horror_3d`, `mythology_epic`, `desi_comedy_2d`).

---

## Architecture & $0/Month Stack

| Stage | Module | Service / Engine | Free Tier Capacity |
| :--- | :--- | :--- | :--- |
| **1. Topic Queue** | `modules/topic_manager.py` | `topics.json` + Gemini Auto-Replenish | Unlimited non-duplicate topics |
| **2. Script & Bible** | `modules/script_generator.py` | Gemini (`gemini-3.5-flash-lite`) | Free AI Studio tier |
| **3. Hindi Audio + Subs** | `modules/tts_engine.py` | Gemini Multi-Voice TTS + `edge-tts` fallback | Auto-rotates 3 TTS models + unlimited `edge-tts` |
| **4. 9:16 Keyframes** | `modules/image_generator.py` | Cloudflare Workers AI (`flux-1-schnell`) | 10,000 Neurons/day (~150+ images/day) |
| **5. Video Render** | `modules/video_renderer.py` | FFmpeg (`h264_nvenc` local / `libx264` CI) | Unlimited (GitHub Actions public repo) |
| **6. Cloud Storage** | `modules/r2_uploader.py` | Cloudflare R2 (S3-compatible) | 10 GB/month free + $0 egress fees |
| **7. Alerts & Upload** | `notifier.py` & `youtube_uploader.py` | Telegram / Discord + YouTube Data API v3 | Free notifications + ~6 uploads/day |

---

## Manual Prerequisites (What You Need to Acquire)

### Required (Core Generation)
1. **Gemini API Key:** Generate at [Google AI Studio](https://aistudio.google.com/apikey) (`GEMINI_API_KEY`).
2. **Cloudflare Account ID & Workers AI Token:** Get `CF_ACCOUNT_ID` and a `Workers AI: Read` API token (`CF_API_TOKEN`) from [Cloudflare Dashboard](https://dash.cloudflare.com) -> **AI -> Workers AI**.
3. **GitHub Repository:** Create a GitHub repo to host the code and run `.github/workflows/generate-short.yml` (use a **Public** repo for unlimited GitHub Actions minutes; `.gitignore` keeps `.env` out of Git).

### Optional (Cloud Storage, Phone Previews & Auto-Publish)
4. **Cloudflare R2 Bucket + S3 Keys:** Create a bucket named `hindi-shorts` in Cloudflare **R2 Object Storage** -> **Manage R2 API Tokens** -> create an **Object Read & Write** token (`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`).
5. **Telegram Bot (or Discord Webhook):** Message `@BotFather` on Telegram (`/newbot`) for `TELEGRAM_BOT_TOKEN` and `@userinfobot` for `TELEGRAM_CHAT_ID`.
6. **YouTube Data API v3 OAuth Credentials:** Enable **YouTube Data API v3** in Google Cloud Console, create an **OAuth 2.0 Desktop App** client (`client_secret.json`), and run `python scripts/get_youtube_token.py` once locally to get `YOUTUBE_REFRESH_TOKEN`.

---

## Micro-Phase Setup & Deployment Plan

### Phase 1: Local Verification (5 Minutes)
- **Step 1.1:** Extract this project and verify `.env` has your `GEMINI_API_KEY`, `CF_ACCOUNT_ID`, and `CF_API_TOKEN`.
- **Step 1.2:** Install dependencies and download the Devanagari font:
  ```powershell
  pip install -r requirements.txt
  python setup_assets.py
  ```
- **Step 1.3:** *(Optional)* Drop a royalty-free flute `.mp3` track into `assets/bgm/sad_flute.mp3` (and commit `assets/bgm/` if you want BGM on GitHub Actions).
- **Step 1.4:** Run a local dry-run without cloud uploads:
  ```powershell
  python generate.py --from-json sample_script.json --no-upload
  ```

### Phase 2: Push Clean Repo to GitHub (3 Minutes)
- **Step 2.1:** Confirm `.gitignore` is present so `.env` and `output/` are never tracked.
- **Step 2.2:** Initialize Git and push:
  ```powershell
  git init
  git add .
  git status   # Verify .env is NOT listed
  git commit -m "feat: complete hindi shorts local and cloud studio"
  git branch -M main
  git remote add origin https://github.com/<YOUR_USERNAME>/hindi-shorts-studio.git
  git push -u origin main
  ```

### Phase 3: Configure GitHub Secrets & Test Cloud Render (4 Minutes)
- **Step 3.1:** Open **GitHub Repo -> Settings -> Secrets and variables -> Actions -> New repository secret**.
- **Step 3.2:** Add `GEMINI_API_KEY`, `CF_ACCOUNT_ID`, and `CF_API_TOKEN`.
- **Step 3.3:** Open the **Actions** tab -> **Auto-Generate & Publish Hindi Short** -> **Run workflow**.
- **Step 3.4:** Download `hindi-short-1` from the workflow **Artifacts** section and inspect `final_short.mp4`.

### Phase 4: Enable Cloudflare R2 + Telegram/Discord Previews (5 Minutes)
- **Step 4.1:** Add `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, and `R2_BUCKET_NAME` (`hindi-shorts`) to GitHub Secrets.
- **Step 4.2:** Add `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` (or `DISCORD_WEBHOOK_URL`) to GitHub Secrets.
- **Step 4.3:** Trigger **Run workflow** again—you will receive the rendered `.mp4` and R2 link directly on your phone.

### Phase 5: Enable YouTube Shorts Auto-Upload (5 Minutes)
- **Step 5.1:** Place your Google Cloud `client_secret.json` in the project root locally and run:
  ```powershell
  python scripts/get_youtube_token.py
  ```
- **Step 5.2:** Add `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, and `YOUTUBE_REFRESH_TOKEN` to GitHub Secrets.
- **Step 5.3:** Run a test workflow with `youtube_privacy: private` to verify the Short appears in YouTube Studio, then switch to `public` for hands-free daily publishing at 10:00 AM & 6:00 PM IST.
