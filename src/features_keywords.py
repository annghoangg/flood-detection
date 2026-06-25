"""
features_keywords.py - Keyword-based binary/count features from text.

Text = title + description + user_tags (lowercased, combined).

Groups:
  flood:    flood, flooding, flooded, inundation, submerged, waterlogged,
            overflow, flash flood, river overflow
  rain:     rain, rainfall, heavy rain, storm, hurricane, typhoon,
            cyclone, monsoon
  storm:    storm, hurricane, typhoon, cyclone (subset for dedicated flag)
  water:    water, river, lake, sea, canal, dam, drainage
  disaster: disaster, emergency, rescue, evacuation, damage, destroyed

Features produced:
  has_flood_keyword, has_rain_keyword, has_storm_keyword,
  has_water_keyword, has_disaster_keyword,
  flood_keyword_count, rain_keyword_count, water_keyword_count,
  disaster_keyword_count

Usage (standalone check):
    python src/features_keywords.py
"""

import sys
import re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd


# ─────────────────────────── keyword lists ──────────────────────────────────

FLOOD_KEYWORDS = [
    "flood", "flooding", "flooded", "floods", "floodwater", "floodwaters",
    "inundation", "inundated", "inundacion", "inondation", "submerged",
    "underwater", "waterlogged", "overflow", "overflowing", "overflows",
    "flash flood", "river overflow", "high water", "rising water",
    "hochwasser", "ueberschwemmung", "überschwemmung", "alluvione",
    "banjir", "arviz", "árvíz", "tulva", "crue", "piena", "flut",
]

STRONG_FLOOD_KEYWORDS = [
    "floodwaters", "overflowing", "submerged", "underwater", "sandbag",
    "sandbags", "stranded", "impassable", "high water", "rising water",
    "inondation", "inundacion", "hochwasser", "überschwemmung",
    "alluvione", "banjir", "árvíz", "tulva", "crue", "flut",
]

RAIN_KEYWORDS = [
    "rain", "rainfall", "heavy rain", "storm", "hurricane",
    "typhoon", "cyclone", "monsoon",
]

STORM_KEYWORDS = [
    "storm", "hurricane", "typhoon", "cyclone",
]

WATER_KEYWORDS = [
    "water", "river", "lake", "sea", "canal", "dam", "drainage",
]

DISASTER_KEYWORDS = [
    "disaster", "emergency", "rescue", "evacuation", "evacuated",
    "damage", "damaged", "destroyed", "aftermath",
]

NEGATIVE_ARCHITECTURE_KEYWORDS = [
    "building", "architecture", "construction", "construction site", "built",
    "designed", "century", "brick", "stone", "monument", "heritage",
    "historic", "tower", "skyscraper", "temple", "roman", "cathedral",
    "museum", "landmark", "site", "ruin", "archaeological",
]

NEGATIVE_TRAVEL_LANDSCAPE_KEYWORDS = [
    "trip", "road trip", "mountain", "desert", "skyline", "beautiful",
    "landscape", "travel", "tourism", "streetview", "carretera", "camino",
    "market", "leaves", "garden",
]


def _count_keywords(text: str, keywords: list) -> int:
    """Count how many keyword phrases appear in `text` (lowercased)."""
    t = text.lower()
    return sum(1 for kw in keywords if kw in t)


def _build_text(title, description, user_tags) -> str:
    """Combine all text fields into one string."""
    parts = []
    if title and str(title).strip() not in ("nan", "None", ""):
        parts.append(str(title))
    if description and str(description).strip() not in ("nan", "None", ""):
        parts.append(str(description))
    if user_tags:
        if isinstance(user_tags, list):
            parts.extend(str(t) for t in user_tags)
        elif str(user_tags).strip() not in ("nan", "None", ""):
            parts.append(str(user_tags))
    return " ".join(parts)


def _normalize_text(value) -> str:
    """Return lowercased text for one metadata field."""
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    if str(value).strip() in ("nan", "None", ""):
        return ""
    return str(value).lower()


def extract_keyword_features(df: pd.DataFrame,
                             title_col: str = "title",
                             desc_col: str = "description",
                             tags_col: str = "user_tags") -> pd.DataFrame:
    """
    Given a DataFrame with text columns, return a new DataFrame of keyword features.
    The input df should have an 'image_id' column.
    """
    records = []
    for _, row in df.iterrows():
        title_text = _normalize_text(row.get(title_col, ""))
        desc_text = _normalize_text(row.get(desc_col, ""))
        tags_text = _normalize_text(row.get(tags_col, ""))
        text = _build_text(title_text, desc_text, tags_text)

        flood_cnt   = _count_keywords(text, FLOOD_KEYWORDS)
        strong_flood_cnt = _count_keywords(text, STRONG_FLOOD_KEYWORDS)
        rain_cnt    = _count_keywords(text, RAIN_KEYWORDS)
        storm_cnt   = _count_keywords(text, STORM_KEYWORDS)
        water_cnt   = _count_keywords(text, WATER_KEYWORDS)
        disaster_cnt = _count_keywords(text, DISASTER_KEYWORDS)
        neg_arch_cnt = _count_keywords(text, NEGATIVE_ARCHITECTURE_KEYWORDS)
        neg_travel_cnt = _count_keywords(text, NEGATIVE_TRAVEL_LANDSCAPE_KEYWORDS)

        title_flood_cnt = _count_keywords(title_text, FLOOD_KEYWORDS)
        desc_flood_cnt = _count_keywords(desc_text, FLOOD_KEYWORDS)
        tags_flood_cnt = _count_keywords(tags_text, FLOOD_KEYWORDS)
        title_strong_cnt = _count_keywords(title_text, STRONG_FLOOD_KEYWORDS)
        tags_strong_cnt = _count_keywords(tags_text, STRONG_FLOOD_KEYWORDS)

        records.append({
            "image_id":              str(row.get("image_id", "")),
            "has_flood_keyword":     int(flood_cnt > 0),
            "has_strong_flood_keyword": int(strong_flood_cnt > 0),
            "has_rain_keyword":      int(rain_cnt > 0),
            "has_storm_keyword":     int(storm_cnt > 0),
            "has_water_keyword":     int(water_cnt > 0),
            "has_disaster_keyword":  int(disaster_cnt > 0),
            "has_negative_architecture_keyword": int(neg_arch_cnt > 0),
            "has_negative_travel_keyword": int(neg_travel_cnt > 0),
            "has_flood_in_title":    int(title_flood_cnt > 0),
            "has_flood_in_description": int(desc_flood_cnt > 0),
            "has_flood_in_tags":     int(tags_flood_cnt > 0),
            "has_strong_flood_in_title_or_tags": int(
                title_strong_cnt > 0 or tags_strong_cnt > 0
            ),
            "flood_only_in_description": int(
                desc_flood_cnt > 0 and title_flood_cnt == 0 and tags_flood_cnt == 0
            ),
            "no_flood_keyword":      int(flood_cnt == 0),
            "flood_keyword_count":   flood_cnt,
            "strong_flood_keyword_count": strong_flood_cnt,
            "rain_keyword_count":    rain_cnt,
            "water_keyword_count":   water_cnt,
            "disaster_keyword_count": disaster_cnt,
            "negative_architecture_keyword_count": neg_arch_cnt,
            "negative_travel_keyword_count": neg_travel_cnt,
        })

    return pd.DataFrame(records)


def get_keyword_feature_columns() -> list:
    return [
        "has_flood_keyword",
        "has_strong_flood_keyword",
        "has_rain_keyword",
        "has_storm_keyword",
        "has_water_keyword",
        "has_disaster_keyword",
        "has_negative_architecture_keyword",
        "has_negative_travel_keyword",
        "has_flood_in_title",
        "has_flood_in_description",
        "has_flood_in_tags",
        "has_strong_flood_in_title_or_tags",
        "flood_only_in_description",
        "no_flood_keyword",
        "flood_keyword_count",
        "strong_flood_keyword_count",
        "rain_keyword_count",
        "water_keyword_count",
        "disaster_keyword_count",
        "negative_architecture_keyword_count",
        "negative_travel_keyword_count",
    ]


if __name__ == "__main__":
    import json, config

    # Test on metadata JSON
    with open(config.TRAIN_META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    images = meta.get("images", [])
    rows = []
    for img in images:
        tags = img.get("user_tags", [])
        if isinstance(tags, list):
            tags_str = ", ".join(tags)
        else:
            tags_str = str(tags) if tags else ""
        rows.append({
            "image_id":    img.get("image_id", ""),
            "title":       img.get("title", ""),
            "description": img.get("description", ""),
            "user_tags":   tags_str,
        })
    df_in = pd.DataFrame(rows)
    kw_df = extract_keyword_features(df_in)
    print("Train keyword features sample:")
    print(kw_df.head(5).to_string())
    print("\nPositive flood samples:", kw_df["has_flood_keyword"].sum())
    print("Positive water samples:", kw_df["has_water_keyword"].sum())
