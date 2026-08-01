"""
Gemini linguistic-intelligence client for SignBridge AI.

Wraps Google's Gemini API to turn a raw sign-language gloss sequence into a
grammatically correct, context-aware sentence, plus a non-diagnostic triage
suggestion (likely_category + urgency). Same output shape as the Streamlit
dashboard's translation card, so both stay consistent.

SECURITY: never hardcode API keys in this file or anywhere in the repo.
Always read from the GEMINI_API_KEY environment variable — set it via a
local .env file (see .env.example) or your hosting platform's secret
manager (Render "Environment" tab, `fly secrets set`, etc.).
"""

import os
import json

try:
    from google import genai
    _GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
    GEMINI_AVAILABLE = bool(_GEMINI_KEY)
    _client = genai.Client(api_key=_GEMINI_KEY) if GEMINI_AVAILABLE else None
except ImportError:
    GEMINI_AVAILABLE = False
    _client = None

# Google renames/retires specific Gemini model versions fairly often.
# "gemini-flash-latest" is a stable alias Google keeps pointed at their
# current recommended fast model, which avoids this code going stale.
# Override with GEMINI_MODEL if you want a pinned version instead.
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")

URGENCY_LEVELS = {"LOW", "MEDIUM", "HIGH", "UNKNOWN"}

SYSTEM_PROMPT = (
    "You are a clinical sign-language interpreter assistant used as a "
    "communication aid in an ER. You are NOT a diagnostic tool and must "
    "never state or imply a medical diagnosis.\n\n"
    "Given a sequence of sign-language gloss tokens the patient signed, "
    "respond with ONLY a JSON object (no markdown, no preamble) with "
    "exactly these keys:\n"
    '  "translation": a short, literal, natural sentence expressing what '
    "the patient is communicating. Do not invent symptoms not implied by "
    "the gloss.\n"
    '  "likely_category": ONE broad category label such as "Respiratory", '
    '"Cardiac", "Pain", "Allergic reaction", "Trauma", "Distress", or '
    '"Unclear" — a coarse triage bucket only, never a specific diagnosis.\n'
    '  "urgency": one of "LOW", "MEDIUM", "HIGH" reflecting how quickly a '
    "clinician should attend, based only on the literal signs given.\n"
    '  "note": a short reminder string, always ending with "Requires '
    'clinician confirmation — not a diagnosis."'
)


def _fallback(gloss_sequence: str, note: str = "") -> dict:
    return {
        "translation": f"Raw gloss: {gloss_sequence}" if gloss_sequence else "No input provided.",
        "likely_category": "Unavailable",
        "urgency": "UNKNOWN",
        "note": note or "Gemini unavailable — showing raw gloss only.",
    }


def translate_with_gemini(gloss_sequence: str, model_name: str = None) -> dict:
    """
    Returns a dict: translation, likely_category, urgency, note.
    Never raises — falls back to the raw gloss on any error so callers
    (the MCP tool, the Streamlit UI) never crash on an LLM hiccup.
    """
    if not gloss_sequence or not gloss_sequence.strip():
        return _fallback(gloss_sequence)
    if not GEMINI_AVAILABLE:
        return _fallback(gloss_sequence, "GEMINI_API_KEY not set — set it as an environment variable.")

    try:
        model = model_name or DEFAULT_MODEL
        prompt = f"{SYSTEM_PROMPT}\n\nGloss sequence: {gloss_sequence}"
        interaction = _client.interactions.create(model=model, input=prompt)
        raw = interaction.output_text.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)

        urgency = str(data.get("urgency", "UNKNOWN")).upper()
        if urgency not in URGENCY_LEVELS:
            urgency = "UNKNOWN"

        return {
            "translation": data.get("translation", f"Raw gloss: {gloss_sequence}"),
            "likely_category": data.get("likely_category", "Unclear"),
            "urgency": urgency,
            "note": data.get("note", "Requires clinician confirmation — not a diagnosis."),
        }
    except Exception as e:
        return _fallback(gloss_sequence, f"Gemini error: {e}")
