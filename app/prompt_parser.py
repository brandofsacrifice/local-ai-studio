"""
Pure natural-language prompt parser for SDXL / Illustrious parameters (batch count, aspect ratio, style presets).
"""
import re
from typing import Any, Dict, Optional

from config import ASPECT_MAP, PRESETS, safe_int

WORD_NUMBERS: Dict[str, int] = {
    "one": 1, "a": 1, "an": 1, "single": 1,
    "two": 2, "pair": 2, "couple": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
}


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").lower()).strip("_")
    return (s[:max_len].strip("_") or "creation")


def parse_natural_request(
    raw_text: str,
    preset_id: str = "anime_illustration",
    count_override: Optional[int] = None,
    aspect_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Turn casual English like 'generate me 3 fantasy knights in silver armor' into clean SDXL params."""
    text = (raw_text or "").strip()
    lower = text.lower()

    detected_count = 1
    m_digit = re.search(
        r"\b(?:generate|create|make|render|give\s+me|draw|show\s+me)\s+(?:me\s+)?(\d{1,2})\b",
        lower,
    )
    if not m_digit:
        m_digit = re.search(
            r"\b(\d{1,2})\s+(?:[a-z0-9\-:]+\s+){0,3}(?:pictures?|images?|photos?|pics?|portraits?|wallpapers?|variants?|versions?|anime|waifus?|girls?|knights?|heroes?|heroines?|characters?|scenes?|backgrounds?|sprites?|renders?|shots?)\b",
            lower,
        )
    if m_digit:
        detected_count = int(m_digit.group(1))
    else:
        m_word = re.search(
            r"\b(?:generate|create|make|render|give\s+me|draw|show\s+me)\s+(?:me\s+)?(?:a\s+)?(one|two|three|four|five|six|seven|eight|pair|couple)\b",
            lower,
        )
        if m_word:
            detected_count = WORD_NUMBERS.get(m_word.group(1), 1)

    count = safe_int(count_override, detected_count, 1, 8) if count_override else max(1, min(8, detected_count))

    detected_aspect = "portrait"
    if any(k in lower for k in ["wallpaper", "widescreen", "16:9", "cinematic", "panoramic", "banner"]):
        detected_aspect = "wide"
    elif any(k in lower for k in ["landscape", "horizontal", "wide shot", "scenery", "background", "stage"]):
        detected_aspect = "landscape"
    elif any(k in lower for k in ["square", "icon", "avatar", "1:1"]):
        detected_aspect = "square"
    elif preset_id == "scenery":
        detected_aspect = "wide"
    elif preset_id == "sprite":
        detected_aspect = "square"

    aspect = aspect_override if (aspect_override in ASPECT_MAP) else detected_aspect
    width, height = ASPECT_MAP[aspect]

    effective_preset = preset_id if preset_id in PRESETS else "anime_illustration"
    if effective_preset == "anime_illustration" and any(
        k in lower for k in ["no humans", "scenery only", "landscape only", "empty background"]
    ):
        effective_preset = "scenery"

    cleaned = re.sub(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:generate|create|make|draw|render|give)\s+(?:me\s+)?",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"^(?:a\s+pair\s+of|a\s+couple\s+of|\d{1,2}|one|two|three|four|five|six|seven|eight)\s+(?:pictures?\s+of\s+|images?\s+of\s+|pics?\s+of\s+|photos?\s+of\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"\b(?:pictures?|images?|pics?|photos?)\s+(?:of\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        cleaned = "anime heroine, smiling, sunlit fantasy balcony"

    cleaned_tags = re.sub(
        r"\banime\s+waifus?\b|\bwaifus?\b",
        "1girl, anime heroine, detailed character art",
        cleaned,
        flags=re.IGNORECASE,
    )

    preset = PRESETS[effective_preset]
    compiled_prompt = f"{preset['prefix']}{cleaned_tags}".strip(", ")
    return {
        "raw_text": raw_text,
        "cleaned_subject": cleaned,
        "compiled_prompt": compiled_prompt,
        "default_negative": preset["negative"],
        "preset": effective_preset,
        "count": count,
        "aspect": aspect,
        "width": width,
        "height": height,
    }
