"""Narrative templates for converting SHAP feature attributions to text.

Each feature has a set of phrase templates based on its value and SHAP contribution
direction (positive = increases goal probability, negative = decreases it).
"""

from __future__ import annotations

from typing import Any

# Template format: (condition_fn, positive_template, negative_template)
# Positive = feature increases goal probability
# Negative = feature decreases goal probability

FEATURE_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "distance_to_net": [
        {
            "condition": lambda v: v < 15,
            "positive": "released from just {value:.0f} feet out — point-blank range",
            "negative": "despite being only {value:.0f} feet from the net",
        },
        {
            "condition": lambda v: v < 30,
            "positive": "fired from {value:.0f} feet in the high-danger zone",
            "negative": "the {value:.0f}-foot distance reduced the threat slightly",
        },
        {
            "condition": lambda v: v >= 30,
            "positive": "managed to generate danger despite the {value:.0f}-foot distance",
            "negative": "the {value:.0f}-foot distance significantly reduced the scoring chance",
        },
    ],
    "angle_to_net": [
        {
            "condition": lambda v: v < 15,
            "positive": "from a sharp angle of {value:.1f} degrees, catching the goalie moving",
            "negative": "the tight {value:.1f}-degree angle limited the shooting lane",
        },
        {
            "condition": lambda v: v < 40,
            "positive": "with a favorable {value:.1f}-degree shooting angle",
            "negative": "the moderate {value:.1f}-degree angle was less than ideal",
        },
        {
            "condition": lambda v: True,
            "positive": "from a wide {value:.1f}-degree angle with clear sightlines",
            "negative": "despite the wide angle, other factors reduced the threat",
        },
    ],
    "cross_ice_pass": [
        {
            "condition": lambda v: v == 1,
            "positive": "preceded by a cross-ice pass that likely pulled the goalie laterally",
            "negative": "the cross-ice pass didn't fully exploit the lateral movement",
        },
        {
            "condition": lambda v: v == 0,
            "positive": "even without a cross-ice pass",
            "negative": "without a cross-ice pass to create lateral movement",
        },
    ],
    "is_rebound": [
        {
            "condition": lambda v: v == 1,
            "positive": "a rebound opportunity with the goalie potentially out of position",
            "negative": "the rebound didn't create as much chaos as expected",
        },
        {
            "condition": lambda v: v == 0,
            "positive": "a clean first shot",
            "negative": "not a rebound situation, giving the goalie time to set",
        },
    ],
    "is_rush": [
        {
            "condition": lambda v: v == 1,
            "positive": "generated off the rush before the defense could recover",
            "negative": "despite the rush, the defense maintained structure",
        },
        {
            "condition": lambda v: v == 0,
            "positive": "a set-play shot",
            "negative": "in a set-play situation without rush speed",
        },
    ],
    "shooter_speed_mph": [
        {
            "condition": lambda v: v > 18,
            "positive": "skating at {value:.1f} mph at release — reducing the goalie's reaction window",
            "negative": "despite {value:.1f} mph skating speed",
        },
        {
            "condition": lambda v: v > 10,
            "positive": "moving at a moderate {value:.1f} mph",
            "negative": "at {value:.1f} mph, the shooter wasn't generating speed-based danger",
        },
        {
            "condition": lambda v: True,
            "positive": "even at a relatively low speed of {value:.1f} mph",
            "negative": "skating at only {value:.1f} mph, giving the goalie time to track",
        },
    ],
    "is_power_play": [
        {
            "condition": lambda v: v == 1,
            "positive": "on the power play with a man advantage",
            "negative": "even on the power play, the advantage was limited",
        },
    ],
    "is_shorthanded": [
        {
            "condition": lambda v: v == 1,
            "positive": "impressively generated shorthanded",
            "negative": "the shorthanded situation reduced scoring probability",
        },
    ],
    "score_diff": [
        {
            "condition": lambda v: v < -1,
            "positive": "trailing by {abs_value} goals, the team was pressing hard",
            "negative": "despite trailing, the desperation didn't translate to quality",
        },
        {
            "condition": lambda v: v > 1,
            "positive": "with a comfortable lead, playing with confidence",
            "negative": "with a lead, the team may have been playing conservatively",
        },
    ],
    "in_slot": [
        {
            "condition": lambda v: v == 1,
            "positive": "from the slot — the highest-danger shooting zone",
            "negative": "even from the slot",
        },
    ],
    "goalie_season_sv_pct": [
        {
            "condition": lambda v: v > 0.920,
            "positive": "even against a goalie posting a {value:.3f} save percentage",
            "negative": "facing a goalie with an elite {value:.3f} save percentage",
        },
        {
            "condition": lambda v: v > 0,
            "positive": "against a goalie posting a {value:.3f} save percentage",
            "negative": "the goalie's {value:.3f} save percentage worked against the shooter",
        },
    ],
}

# Percentile descriptions for context
PERCENTILE_LABELS = {
    (0, 10): "well below average",
    (10, 25): "below average",
    (25, 40): "slightly below average",
    (40, 60): "average",
    (60, 75): "above average",
    (75, 90): "well above average",
    (90, 100): "elite",
}


def get_feature_narrative(
    feature_name: str,
    feature_value: float,
    shap_value: float,
) -> str | None:
    """Get a narrative phrase for a single feature contribution.

    Args:
        feature_name: Name of the feature.
        feature_value: Raw feature value.
        shap_value: SHAP attribution value.

    Returns:
        Narrative phrase or None if no template matches.
    """
    templates = FEATURE_TEMPLATES.get(feature_name)
    if not templates:
        return None

    is_positive = shap_value > 0

    for template in templates:
        condition = template["condition"]
        if condition(feature_value):
            key = "positive" if is_positive else "negative"
            phrase = template.get(key)
            if phrase:
                return phrase.format(
                    value=feature_value,
                    abs_value=abs(feature_value),
                    shap=shap_value,
                    abs_shap=abs(shap_value),
                )
    return None


def get_percentile_label(percentile: float) -> str:
    """Get a descriptive label for a percentile value."""
    for (low, high), label in PERCENTILE_LABELS.items():
        if low <= percentile < high:
            return label
    return "elite"
