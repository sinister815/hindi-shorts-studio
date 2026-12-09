"""
Downloads NotoSansDevanagari-Bold.ttf into assets/fonts/ so FFmpeg renders
Hindi matras (conjuncts) accurately on Windows 11.
"""

from pathlib import Path
import requests

FONT_URL = (
    "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/"
    "NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf"
)
FONT_FALLBACK_URL = (
    "https://raw.githubusercontent.com/notofonts/devanagari/main/fonts/"
    "NotoSansDevanagari/full/ttf/NotoSansDevanagari-Bold.ttf"
)


def main():
    fonts_dir = Path("assets/fonts")
    fonts_dir.mkdir(parents=True, exist_ok=True)
    target = fonts_dir / "NotoSansDevanagari-Bold.ttf"

    if target.exists():
        print(f"[OK] Font already exists: {target}")
        return

    for url in (FONT_FALLBACK_URL, FONT_URL):
        try:
            print(f"[SETUP] Downloading Devanagari font from {url}...")
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            target.write_bytes(r.content)
            print(f"[OK] Saved font to {target}")
            return
        except Exception as e:
            print(f"[WARN] Download failed ({e}), trying fallback...")

    print("[ERROR] Could not auto-download font. Download 'Noto Sans Devanagari Bold' from Google Fonts and place it in assets/fonts/.")


if __name__ == "__main__":
    main()
