"""
SignBridge AI — MCP Server

Exposes three tools over the Model Context Protocol so any MCP-compatible
client (an MCP inspector, Claude, another agent, or the hackathon judges'
tooling) can call them directly against a live public URL:

  - translate_signs            : gloss sequence -> clinical sentence + triage hint
  - lookup_context_dictionary  : single gloss token -> plain-English meaning
  - generate_speech_payload    : sentence -> text/SSML payload for any TTS engine

Run locally:
    python server.py
    (reads GEMINI_API_KEY, PORT, MCP_TRANSPORT from environment — see .env.example)

Deploy: see ../MCP_DEPLOY_GUIDE.md for Render and Fly.io step-by-step instructions.
"""

import os
from fastmcp import FastMCP

from gemini_client import translate_with_gemini
from context_dictionary import CONTEXT_DICTIONARY, find_closest_terms

mcp = FastMCP("SignBridge AI Translator")


@mcp.tool()
def translate_signs(gloss_sequence: str) -> dict:
    """
    Translate a space-separated sequence of sign-language gloss tokens
    (e.g. "HELP CHEST PAIN") into a natural clinical sentence, plus a
    non-diagnostic triage suggestion (likely_category + urgency level).

    This is decision-support only — it never states or implies a medical
    diagnosis. Every result must be confirmed by a clinician before acting
    on it.
    """
    return translate_with_gemini(gloss_sequence)


@mcp.tool()
def lookup_context_dictionary(term: str) -> dict:
    """
    Look up a single sign-language gloss token (e.g. "CHEST", "THUMBS_UP")
    and return its plain-English meaning, usage category, and a default
    urgency hint. If the exact term isn't in the built-in dictionary,
    returns the closest fuzzy matches instead of failing outright.
    """
    key = term.strip().upper().replace(" ", "_")
    if key in CONTEXT_DICTIONARY:
        return {"term": key, "found": True, **CONTEXT_DICTIONARY[key]}

    suggestions = find_closest_terms(key)
    return {
        "term": key,
        "found": False,
        "message": "Term not found in the built-in ER gloss dictionary.",
        "suggestions": suggestions,
    }


@mcp.tool()
def generate_speech_payload(text: str, voice: str = "neutral") -> dict:
    """
    Prepare a speech-ready payload for a given clinical sentence: plain
    text plus a lightweight SSML wrapper that any downstream TTS engine
    (browser Web Speech API, a cloud TTS service, pyttsx3, etc.) can
    consume directly.

    Note: this server has no audio hardware and does not synthesize audio
    bytes itself — it prepares the payload for whichever TTS engine the
    calling client has available.
    """
    if not text or not text.strip():
        return {"error": "No text provided."}

    safe_text = text.strip().replace("&", "and")
    ssml = f'<speak><prosody rate="medium">{safe_text}</prosody></speak>'

    return {
        "text": safe_text,
        "ssml": ssml,
        "voice_hint": voice,
        "note": "Feed this into your TTS engine of choice (browser Web Speech API, cloud TTS, pyttsx3).",
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    # "http" (a.k.a. streamable-http) is the current MCP-recommended transport
    # for a publicly reachable server. If your installed fastmcp version uses
    # different naming, override with the MCP_TRANSPORT env var — check
    # `pip show fastmcp` and the FastMCP docs if this errors on startup.
    transport = os.environ.get("MCP_TRANSPORT", "http")
    mcp.run(transport=transport, host="0.0.0.0", port=port)
