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

_NUM_TOKEN = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|pair|couple)"
_OUTPUT_NOUN = r"(?:pictures?|images?|photos?|pics?|portraits?|wallpapers?|variants?|variations?|versions?|renders?|shots?)"
_ACTION_VERB = r"(?:generate|create|make|render|give|draw|show)"


def _parse_num_token(tok: str) -> int:
    t = (tok or "").strip().lower()
    if t.isdigit():
        return int(t)
    return WORD_NUMBERS.get(t, 1)


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").lower()).strip("_")
    return (s[:max_len].strip("_") or "creation")


def parse_natural_request(
    raw_text: str,
    preset_id: str = "anime_illustration",
    count_override: Optional[int] = None,
    aspect_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Turn casual English like 'generate me 3 fantasy knights' or '2 images of 3 knights' into SDXL params,
    while preserving subject quantities ('2 knights fighting each other' -> 1 image of 2 knights)
    and honoring a 100% literal 'raw' preset mode.
    """
    text = (raw_text or "").strip()
    lower = text.lower()
    effective_preset = preset_id if preset_id in PRESETS else "anime_illustration"
    is_literal_raw = effective_preset == "raw"

    detected_count = 1
    matched_output_noun = False
    matched_leading_verb = False

    if not is_literal_raw:
        # 1. Explicit output-artifact noun ("2 images of 3 knights", "4 cinematic portraits", "make 3 variations of...")
        m_out = re.search(
            rf"\b({_NUM_TOKEN})\s+(?:[a-z0-9\-:]+\s+){{0,3}}{_OUTPUT_NOUN}\b",
            lower,
        )
        if m_out:
            detected_count = _parse_num_token(m_out.group(1))
            matched_output_noun = True
        else:
            # 2. Explicit leading command verb + count ("generate me 3 silver knights", "create a pair of heroines")
            m_verb = re.match(
                rf"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?{_ACTION_VERB}\s+(?:me\s+)?(?:a\s+)?({_NUM_TOKEN})\b",
                lower,
            )
            if m_verb:
                detected_count = _parse_num_token(m_verb.group(1))
                matched_leading_verb = True

    count = safe_int(count_override, detected_count, 1, 8) if count_override else max(1, min(8, detected_count))

    # Aspect ratio detection: explicit orientation terms take precedence over mood/setting words ("cinematic", "background")
    detected_aspect = "portrait"
    if any(k in lower for k in ["widescreen", "16:9", "wallpaper", "panoramic", "banner"]):
        detected_aspect = "wide"
    elif any(k in lower for k in ["square", "1:1", "icon", "avatar"]):
        detected_aspect = "square"
    elif any(k in lower for k in ["landscape", "horizontal", "wide shot"]):
        detected_aspect = "landscape"
    elif re.search(r"\b(?:portraits?|vertical|9:16|3:4)\b", lower):
        detected_aspect = "portrait"
    elif "cinematic" in lower or re.search(r"\bwide\b", lower):
        detected_aspect = "wide"
    elif any(k in lower for k in ["scenery", "background", "stage"]):
        detected_aspect = "landscape"
    elif effective_preset == "scenery":
        detected_aspect = "wide"
    elif effective_preset == "sprite":
        detected_aspect = "square"

    aspect = aspect_override if (aspect_override in ASPECT_MAP) else detected_aspect
    width, height = ASPECT_MAP[aspect]

    if is_literal_raw:
        literal_prompt = text or "1girl, solo"
        return {
            "raw_text": raw_text,
            "cleaned_subject": literal_prompt,
            "compiled_prompt": literal_prompt,
            "default_negative": PRESETS["raw"]["negative"],
            "preset": "raw",
            "count": count,
            "aspect": aspect,
            "width": width,
            "height": height,
        }

    if effective_preset == "anime_illustration" and any(
        k in lower for k in ["no humans", "scenery only", "landscape only", "empty background"]
    ):
        effective_preset = "scenery"

    cleaned = re.sub(
        rf"^(?:please\s+|can\s+you\s+|could\s+you\s+)?{_ACTION_VERB}\s+(?:me\s+)?",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    if matched_output_noun:
        # Strip leading "<count> [adjectives] pictures/images/variations of " or "<count> pictures of "
        cleaned = re.sub(
            rf"^(?:a\s+pair\s+of|a\s+couple\s+of|{_NUM_TOKEN})\s+(?:pictures?|images?|photos?|pics?|variants?|variations?|versions?|renders?|shots?)\s+(?:of\s+)?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(
            rf"^(?:a\s+pair\s+of|a\s+couple\s+of|{_NUM_TOKEN})\s+(?=(?:[a-z0-9\-:]+\s+){{0,3}}{_OUTPUT_NOUN}\b)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
    elif matched_leading_verb:
        cleaned = re.sub(
            rf"^(?:a\s+pair\s+of|a\s+couple\s+of|{_NUM_TOKEN})\s+(?:of\s+)?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

    cleaned = re.sub(
        r"^(?:a\s+|an\s+)?(?:pictures?|images?|pics?|photos?|variations?|variants?|renders?)\s+of\s+",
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
