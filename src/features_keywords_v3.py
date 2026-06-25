"""
features_keywords_v3.py - Aggressive multilingual/event keyword features.

This variant extends v2 with terms that were highly correlated in train.
It is more powerful but more likely to overfit local train patterns, so compare
it against v2 on validation before using it for final submission.
"""

import pandas as pd

from features_keywords_v2 import (
    DISASTER_KEYWORDS,
    FLOOD_KEYWORDS,
    NEGATIVE_ARCHITECTURE_KEYWORDS,
    NEGATIVE_TRAVEL_LANDSCAPE_KEYWORDS,
    RAIN_KEYWORDS,
    STORM_KEYWORDS,
    STRONG_FLOOD_KEYWORDS,
    WATER_KEYWORDS,
    _build_fields,
    _count_keywords,
    _has,
)


MULTILINGUAL_FLOOD_KEYWORDS = [
    "inondation", "inundacion", "inundaci", "hochwasser", "ueberschwemmung",
    "\u00fcberschwemmung", "alluvione", "banjir", "\u00e1rv\u00edz",
    "tulva", "crue", "piena", "flut", "enchente", "riada",
]

EVENT_LOCATION_KEYWORDS = [
    "irene", "brisbane", "dresden", "budapest", "surrey", "memphis",
    "jakarta", "vietnam", "boulder", "cumbria", "worcester", "hoboken",
    "georgetown", "new brunswick", "haiti", "manila",
]

SURFACE_WATER_KEYWORDS = [
    "puddle", "splash", "swamp", "swollen", "overflowing", "floodwaters",
    "underwater", "submerged", "sandbags", "passable", "impassable",
]

HISTORICAL_CONTEXT_KEYWORDS = [
    "ancient", "roman", "century", "rebuilt", "restored", "built",
    "designed", "monument", "heritage", "historic", "archaeological",
    "temple", "cathedral", "museum", "ruin", "ruins",
]


def extract_keyword_features(
    df: pd.DataFrame,
    title_col: str = "title",
    desc_col: str = "description",
    tags_col: str = "user_tags",
) -> pd.DataFrame:
    records = []
    flood_like = FLOOD_KEYWORDS + MULTILINGUAL_FLOOD_KEYWORDS
    strong_like = STRONG_FLOOD_KEYWORDS + SURFACE_WATER_KEYWORDS + MULTILINGUAL_FLOOD_KEYWORDS

    for _, row in df.iterrows():
        title, desc, tags, all_text = _build_fields(row, title_col, desc_col, tags_col)

        flood_cnt = _count_keywords(all_text, flood_like)
        rain_cnt = _count_keywords(all_text, RAIN_KEYWORDS)
        storm_cnt = _count_keywords(all_text, STORM_KEYWORDS)
        water_cnt = _count_keywords(all_text, WATER_KEYWORDS)
        disaster_cnt = _count_keywords(all_text, DISASTER_KEYWORDS)

        has_flood_title = _has(title, flood_like)
        has_flood_desc = _has(desc, flood_like)
        has_flood_tags = _has(tags, flood_like)
        has_flood_title_or_tags = int(has_flood_title or has_flood_tags)

        strong_cnt = _count_keywords(all_text, strong_like)
        surface_cnt = _count_keywords(all_text, SURFACE_WATER_KEYWORDS)
        multilingual_cnt = _count_keywords(all_text, MULTILINGUAL_FLOOD_KEYWORDS)
        event_cnt = _count_keywords(all_text, EVENT_LOCATION_KEYWORDS)
        historical_cnt = _count_keywords(all_text, HISTORICAL_CONTEXT_KEYWORDS)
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
            "multilingual_flood_count": multilingual_cnt,
            "has_multilingual_flood": int(multilingual_cnt > 0),
            "surface_water_count": surface_cnt,
            "has_surface_water": int(surface_cnt > 0),
            "event_location_count": event_cnt,
            "has_event_location": int(event_cnt > 0),
            "historical_context_count": historical_cnt,
            "has_historical_context": int(historical_cnt > 0),
            "flood_with_historical_context": int(flood_cnt > 0 and historical_cnt > 0),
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
        "multilingual_flood_count", "has_multilingual_flood",
        "surface_water_count", "has_surface_water",
        "event_location_count", "has_event_location",
        "historical_context_count", "has_historical_context",
        "flood_with_historical_context",
    ]
