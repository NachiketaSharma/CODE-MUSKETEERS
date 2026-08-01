"""
Small, hand-curated dictionary of ER-relevant sign-language gloss tokens.
Used by the lookup_context_dictionary MCP tool. Expand this as your gesture
classifier (see the main app's hand_tracker.py) recognizes more signs.

Every entry is a coarse, non-diagnostic hint — always paired with a
reminder that a clinician must confirm anything urgency-related.
"""

import difflib

CONTEXT_DICTIONARY = {
    "HELP": {
        "meaning": "Patient is requesting immediate assistance.",
        "category": "Distress",
        "default_urgency": "HIGH",
    },
    "CHEST": {
        "meaning": "Patient is indicating their chest.",
        "category": "Cardiac / Respiratory",
        "default_urgency": "HIGH",
    },
    "PAIN": {
        "meaning": "Patient is signaling pain; location unspecified without further context.",
        "category": "Pain",
        "default_urgency": "MEDIUM",
    },
    "CANNOT_BREATHE": {
        "meaning": "Patient is indicating difficulty breathing.",
        "category": "Respiratory",
        "default_urgency": "HIGH",
    },
    "ALLERGY": {
        "meaning": "Patient is indicating an allergic reaction.",
        "category": "Allergic reaction",
        "default_urgency": "HIGH",
    },
    "EMERGENCY": {
        "meaning": "Patient is indicating a general emergency.",
        "category": "Distress",
        "default_urgency": "HIGH",
    },
    "THUMBS_UP": {
        "meaning": "Affirmative — 'yes' or 'I am okay'.",
        "category": "Confirmation",
        "default_urgency": "LOW",
    },
    "THUMBS_DOWN": {
        "meaning": "Negative — 'no' or 'not okay'.",
        "category": "Confirmation",
        "default_urgency": "MEDIUM",
    },
    "OPEN_HAND": {
        "meaning": "Open palm — often a 'stop'/'wait' gesture, or a neutral resting sign.",
        "category": "General",
        "default_urgency": "LOW",
    },
    "FIST": {
        "meaning": "Closed fist — context-dependent; may indicate tension or a specific sign.",
        "category": "General",
        "default_urgency": "UNKNOWN",
    },
    "POINTING": {
        "meaning": "Indicating a specific direction or body location.",
        "category": "General",
        "default_urgency": "UNKNOWN",
    },
    "PEACE": {
        "meaning": "Peace/victory sign — commonly neutral, sometimes 'two' in counting contexts.",
        "category": "General",
        "default_urgency": "LOW",
    },
}


def find_closest_terms(term: str, n: int = 3) -> list:
    """Fuzzy-match a mistyped or unrecognized term against known dictionary keys."""
    return difflib.get_close_matches(term, CONTEXT_DICTIONARY.keys(), n=n, cutoff=0.4)
