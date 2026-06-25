"""
features_keywords_v2.py - Conservative field-aware keyword features.

This is a non-destructive replacement candidate for features_keywords.py.
It keeps the original feature columns and adds rule features discovered from
train metadata analysis:
  - flood signals split by title / description / tags
  - strong flood terms such as submerged, floodwaters, sandbags
  - negative architecture / construction context
  - description-only flood flag, which is noisier than title/tags
"""

import re

import pandas as pd


FLOOD_KEYWORDS = [
    "flood", "flooding", "flooded", "floods", "floodwater", "floodwaters",
    "inundation", "submerged", "waterlogged", "overflow", "flash flood",
    "river overflow",
]

RAIN_KEYWORDS = [
    "rain", "rainfall", "heavy rain", "storm", "hurricane", "typhoon",
    "cyclone", "monsoon", "downpour", "torrential",
]

STORM_KEYWORDS = ["storm", "hurricane", "typhoon", "cyclone", "irene"]

WATER_KEYWORDS = [
    "water", "river", "lake", "sea", "canal", "dam", "drainage",
    "overflow", "submerged", "underwater",
]

DISASTER_KEYWORDS = [
    "disaster", "emergency", "rescue", "evacuation", "evacuated",
    "damage", "damaged", "destroyed", "stranded", "impassable",
]

STRONG_FLOOD_KEYWORDS = [
    "floodwaters", "overflowing", "submerged", "underwater", "sandbag",
    "sandbags", "stranded", "impassable", "high water", "rising water",
    "receding", "burst",
]

NEGATIVE_ARCHITECTURE_KEYWORDS = [
    "building", "architecture", "construction", "construction site", "site",
    "built", "designed", "century", "brick", "stone", "monument",
    "heritage", "historic", "tower", "skyscraper", "temple", "roman",
    "cathedral", "museum", "landmark",
]

NEGATIVE_TRAVEL_LANDSCAPE_KEYWORDS = [
    "trip", "road trip", "mountain", "desert", "skyline", "beautiful",
    "landscape", "travel", "tourism", "streetview", "carretera", "camino",
    "market", "leaves",
]


def _safe_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    text = str(value)
    if text.strip() in {"nan", "None", "null"}:
        return ""
    return text


def _normalize(text: str) -> str:
    text = _safe_text(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[_\-]+", " ", text)
    return text


def _count_keywords(text: str, keywords: list[str]) -> int:
    t = _normalize(text)
    return sum(1 for kw in keywords if kw in t)


def _has(text: str, keywords: list[str]) -> int:
    return int(_count_keywords(text, keywords) > 0)


def _build_fields(row, title_col: str, desc_col: str, tags_col: str) -> tuple[str, str, str, str]:
    title = _safe_text(row.get(title_col, ""))
    desc = _safe_text(row.get(desc_col, ""))
    tags = _safe_text(row.get(tags_col, ""))
    all_text = " ".join([title, desc, tags])
    return title, desc, tags, all_text


def extract_keyword_features(
    df: pd.DataFrame,
    title_col: str = "title",
    desc_col: str = "description",
    tags_col: str = "user_tags",
) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        title, desc, tags, all_text = _build_fields(row, title_col, desc_col, tags_col)

        flood_cnt = _count_keywords(all_text, FLOOD_KEYWORDS)
        rain_cnt = _count_keywords(all_text, RAIN_KEYWORDS)
        storm_cnt = _count_keywords(all_text, STORM_KEYWORDS)
        water_cnt = _count_keywords(all_text, WATER_KEYWORDS)
        disaster_cnt = _count_keywords(all_text, DISASTER_KEYWORDS)

        has_flood_title = _has(title, FLOOD_KEYWORDS)
        has_flood_desc = _has(desc, FLOOD_KEYWORDS)
        has_flood_tags = _has(tags, FLOOD_KEYWORDS)
        has_flood_title_or_tags = int(has_flood_title or has_flood_tags)

        strong_cnt = _count_keywords(all_text, STRONG_FLOOD_KEYWORDS)
        neg_arch_cnt = _count_keywords(all_text, NEGATIVE_ARCHITECTURE_KEYWORDS)
        neg_travel_cnt = _count_keywords(all_text, NEGATIVE_TRAVEL_LANDSCAPE_KEYWORDS)

        records.append({
            "image_id": str(row.get("image_id", "")),
            "has_flood_keyword": int(flood_cnt > 0),
            "has_rain_keyword": int(rain_cnt > 0),
            "has_storm_keyword": int(storm_cnt > 0),
            "has_water_keyword": int(water_cnt > 0),
            "has_disaster_keyword": int(disaster_cnt > 0),
            "flood_keyword_count": flood_cnt,
            "rain_keyword_count": rain_cnt,
            "water_keyword_count": water_cnt,
            "disaster_keyword_count": disaster_cnt,
            "has_flood_title": has_flood_title,
            "has_flood_description": has_flood_desc,
            "has_flood_tags": has_flood_tags,
            "has_flood_title_or_tags": has_flood_title_or_tags,
            "flood_only_in_description": int(has_flood_desc and not has_flood_title_or_tags),
            "strong_flood_keyword_count": strong_cnt,
            "has_strong_flood_keyword": int(strong_cnt > 0),
            "negative_architecture_count": neg_arch_cnt,
            "has_negative_architecture": int(neg_arch_cnt > 0),
            "negative_travel_count": neg_travel_cnt,
            "has_negative_travel": int(neg_travel_cnt > 0),
            "flood_with_negative_architecture": int(flood_cnt > 0 and neg_arch_cnt > 0),
            "no_flood_keyword": int(flood_cnt == 0),
        })

    return pd.DataFrame(records)


def get_keyword_feature_columns() -> list[str]:
    return [
        "has_flood_keyword", "has_rain_keyword", "has_storm_keyword",
        "has_water_keyword", "has_disaster_keyword",
        "flood_keyword_count", "rain_keyword_count",
        "water_keyword_count", "disaster_keyword_count",
        "has_flood_title", "has_flood_description", "has_flood_tags",
        "has_flood_title_or_tags", "flood_only_in_description",
        "strong_flood_keyword_count", "has_strong_flood_keyword",
        "negative_architecture_count", "has_negative_architecture",
        "negative_travel_count", "has_negative_travel",
        "flood_with_negative_architecture", "no_flood_keyword",
    ]
