"""
SignBridge AI — Real-time Sign-to-Speech Clinical Console
Medical ER Dashboard | Streamlit + MediaPipe + OpenCV + Claude
Apple-glass visual theme.
"""

import os
import json
import time
from collections import deque

import cv2
import numpy as np
import streamlit as st
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

try:
    import anthropic
    LLM_AVAILABLE = bool(os.environ.get("ANTHROPIC_API_KEY"))
except ImportError:
    LLM_AVAILABLE = False

MODEL_PATH = "hand_landmarker.task"
GLOSS_WINDOW_SIZE = 12
GLOSS_STABILITY_THRESHOLD = 8
LLM_TRIGGER_INTERVAL = 3.0
SAFETY_KEYWORDS = {"PAIN", "ALLERGY", "CANNOT BREATHE", "CHEST", "EMERGENCY", "HELP"}

DEMO_SCRIPT = ["HELP", "CHEST", "PAIN", "CANNOT_BREATHE"]
DEMO_HOLD_TICKS = 10
DEMO_TICK_SECONDS = 0.22

COLORS = {
    "bg": "#0B0F19", "panel": "#151B2B", "blue": "#2563EB",
    "teal": "#14B8A6", "amber": "#F59E0B", "text": "#EDEFF5",
    "muted": "#9AA4B8", "danger": "#EF4444",
}

# ----------------------------------------------------------------------------
# APPLE-STYLE GLASSMORPHIC CSS
# ----------------------------------------------------------------------------
CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp {{
    background: radial-gradient(circle at 15% 10%, #1e2a4a55 0%, transparent 45%),
                radial-gradient(circle at 85% 0%, #0f766e4d 0%, transparent 40%),
                radial-gradient(circle at 50% 100%, #2563eb33 0%, transparent 50%),
                {COLORS['bg']};
    color: {COLORS['text']};
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', 'Segoe UI', sans-serif;
}}
.block-container {{ padding-top: 1rem; max-width: 1400px; }}
[data-testid="stSidebar"] {{
    background: rgba(21, 27, 43, 0.55);
    backdrop-filter: blur(24px) saturate(160%);
    -webkit-backdrop-filter: blur(24px) saturate(160%);
    border-right: 1px solid rgba(255,255,255,0.06);
}}

/* Glass surface base */
.glass {{
    background: rgba(255,255,255,0.045);
    backdrop-filter: blur(28px) saturate(180%);
    -webkit-backdrop-filter: blur(28px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 22px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.38), inset 0 1px 0 rgba(255,255,255,0.06);
}}

.hero {{
    padding: 26px 30px; margin-bottom: 20px;
}}
.hero h1 {{
    margin: 0; font-size: 28px; font-weight: 800; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #fff, {COLORS['teal']});
    -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.hero p {{ margin: 8px 0 0 0; color: {COLORS['muted']}; font-size: 14px; max-width: 720px; }}
.hero .badge {{
    display: inline-block; background: rgba(20,184,166,0.12); color: {COLORS['teal']};
    border: 1px solid rgba(20,184,166,0.4); padding: 4px 12px; border-radius: 20px;
    font-size: 11px; font-weight: 700; letter-spacing: 1px; margin-right: 8px;
    backdrop-filter: blur(10px);
}}

.card {{ padding: 18px 20px; margin-bottom: 16px; }}
.card h4 {{
    margin: 0 0 4px 0; font-size: 12px; letter-spacing: 1.8px;
    text-transform: uppercase; color: {COLORS['muted']}; font-weight: 600;
}}
.card-caption {{
    margin: 0 0 14px 0; font-size: 12.5px; color: {COLORS['muted']}; opacity: 0.85; line-height: 1.4;
}}
.detected-sign {{
    display: flex; align-items: center; gap: 12px;
    background: rgba(37,99,235,0.1); backdrop-filter: blur(14px);
    border: 1px solid rgba(37,99,235,0.4); border-radius: 16px;
    padding: 12px 16px; margin: 12px 0; font-size: 20px; font-weight: 700;
}}
.detected-sign .emoji {{ font-size: 30px; }}
.detected-sign .conf {{ margin-left: auto; font-size: 12px; color: {COLORS['muted']}; font-weight: 500; }}

.status-row {{ display: flex; gap: 10px; margin-bottom: 16px; }}
.status-pill {{
    flex: 1; text-align: center; padding: 10px 6px; border-radius: 14px;
    font-size: 12px; font-weight: 700; letter-spacing: 0.4px;
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(14px);
}}
.pill-on {{ color: {COLORS['teal']}; border-color: rgba(20,184,166,0.5); box-shadow: 0 0 16px rgba(20,184,166,0.15); }}
.pill-off {{ color: {COLORS['muted']}; }}
.pill-demo {{ color: {COLORS['amber']}; border-color: rgba(245,158,11,0.5); box-shadow: 0 0 16px rgba(245,158,11,0.15); }}

.gloss-token {{
    display: inline-block; background: rgba(37,99,235,0.14);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(37,99,235,0.45); color: #7ba3f5;
    padding: 6px 12px; margin: 4px; border-radius: 12px;
    font-family: 'SF Mono', monospace; font-size: 13px; font-weight: 600;
}}

.translation-box {{
    background: rgba(255,255,255,0.03);
    backdrop-filter: blur(14px);
    border-left: 3px solid {COLORS['teal']};
    border-radius: 14px;
    padding: 14px 16px; font-size: 15.5px;
    line-height: 1.55; min-height: 60px;
}}

.confidence-track {{
    background: rgba(255,255,255,0.05); border-radius: 10px; height: 14px;
    overflow: hidden; border: 1px solid rgba(255,255,255,0.08);
}}
.confidence-fill {{
    height: 100%; background: linear-gradient(90deg, {COLORS['teal']}, {COLORS['blue']});
    box-shadow: 0 0 12px rgba(20,184,166,0.5);
    transition: width 0.3s ease;
}}

.alert-badge {{
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(239,68,68,0.12); backdrop-filter: blur(10px);
    border: 1px solid rgba(239,68,68,0.55);
    color: #ff8080; padding: 7px 14px; border-radius: 20px;
    font-size: 12px; font-weight: 700; margin: 4px 6px 0 0;
    animation: pulseGlow 1.6s infinite;
}}
@keyframes pulseGlow {{
    0% {{ box-shadow: 0 0 0px rgba(239,68,68,0.4); }}
    50% {{ box-shadow: 0 0 14px rgba(239,68,68,0.55); }}
    100% {{ box-shadow: 0 0 0px rgba(239,68,68,0.4); }}
}}
.no-alert {{ color: {COLORS['muted']}; font-size: 13px; }}

.triage-box {{
    background: rgba(255,255,255,0.03); backdrop-filter: blur(14px);
    border-radius: 14px; padding: 14px 16px;
}}
.triage-row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }}
.triage-label {{ font-size: 12px; color: {COLORS['muted']}; min-width: 90px; }}
.triage-category {{
    font-size: 15px; font-weight: 700; color: {COLORS['text']};
}}
.urgency-badge {{
    display: inline-block; padding: 5px 14px; border-radius: 20px;
    font-size: 12px; font-weight: 800; letter-spacing: 0.5px;
    backdrop-filter: blur(10px);
}}
.urgency-LOW {{ background: rgba(20,184,166,0.15); color: {COLORS['teal']}; border: 1px solid rgba(20,184,166,0.5); }}
.urgency-MEDIUM {{ background: rgba(245,158,11,0.15); color: {COLORS['amber']}; border: 1px solid rgba(245,158,11,0.5); }}
.urgency-HIGH {{
    background: rgba(239,68,68,0.18); color: #ff8080; border: 1px solid rgba(239,68,68,0.6);
    animation: pulseGlow 1.4s infinite;
}}
.urgency-UNKNOWN {{ background: rgba(255,255,255,0.06); color: {COLORS['muted']}; border: 1px solid rgba(255,255,255,0.15); }}
.triage-disclaimer {{
    font-size: 11.5px; color: {COLORS['muted']}; margin-top: 10px; font-style: italic;
    border-top: 1px solid rgba(255,255,255,0.08); padding-top: 8px;
}}

.camera-placeholder {{
    background: rgba(255,255,255,0.03); border: 1px dashed rgba(255,255,255,0.12);
    border-radius: 16px; padding: 60px 20px; text-align: center; color: {COLORS['muted']};
    font-size: 14px;
}}

.footer-note {{ color: {COLORS['muted']}; font-size: 12px; text-align: center; margin-top: 24px; opacity: 0.7; }}

.ps-row {{ display: flex; gap: 16px; margin-bottom: 20px; }}
.ps-card {{ flex: 1; padding: 18px 20px; }}
.ps-card h5 {{
    margin: 0 0 8px 0; font-size: 13px; letter-spacing: 1px; text-transform: uppercase;
    font-weight: 700;
}}
.ps-problem h5 {{ color: #ff8080; }}
.ps-solution h5 {{ color: {COLORS['teal']}; }}
.ps-card p {{ margin: 0; font-size: 13.5px; color: {COLORS['text']}; line-height: 1.5; opacity: 0.9; }}

/* Native Streamlit widget glass polish */
.stButton>button {{
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    color: {COLORS['text']} !important;
    border-radius: 14px !important;
    backdrop-filter: blur(10px);
    transition: all 0.2s ease;
}}
.stButton>button:hover {{
    border-color: rgba(20,184,166,0.6) !important;
    box-shadow: 0 0 14px rgba(20,184,166,0.2);
}}
[data-testid="stExpander"] {{
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(10px);
}}
</style>
"""

# ----------------------------------------------------------------------------
# HAND LANDMARKER (cached, real camera mode only)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_hand_landmarker():
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5, running_mode=mp_vision.RunningMode.VIDEO,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


# Standard MediaPipe 21-point hand skeleton connections.
# Hardcoded because mp.solutions.hands is not reliably present across
# MediaPipe versions once you're using the newer Tasks API (HandLandmarker).
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
)


def draw_landmarks(frame, result):
    h, w, _ = frame.shape
    for hand_landmarks in result.hand_landmarks:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (37, 99, 235), 2)
        for p in pts:
            cv2.circle(frame, p, 3, (20, 184, 166), -1)
    return frame


def classify_gesture(hand_landmarks_list):
    """
    Heuristic hand-shape classifier using MediaPipe's 21 hand landmarks.
    Returns (gesture_token, confidence). This is geometry-based (not a
    trained ML model) — swap in a trained classifier for production use,
    but it correctly distinguishes the common signs below.
    """
    if not hand_landmarks_list:
        return None, 0.0

    lm = hand_landmarks_list[0]
    wrist = lm[0]

    def dist(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    # A finger is "curled" if its tip sits closer to the wrist than its
    # own pip joint does — i.e. it's folded back into the palm.
    def curled(tip_idx, pip_idx):
        return dist(lm[tip_idx], wrist) < dist(lm[pip_idx], wrist)

    index_curled = curled(8, 6)
    middle_curled = curled(12, 10)
    ring_curled = curled(16, 14)
    pinky_curled = curled(20, 18)
    curled_count = sum([index_curled, middle_curled, ring_curled, pinky_curled])

    thumb_tip, thumb_ip = lm[4], lm[3]
    thumb_extended = dist(thumb_tip, wrist) > dist(thumb_ip, wrist) * 1.05
    # In image coordinates, y grows downward — so a negative offset means
    # the thumb tip sits above the wrist (pointing up).
    vertical_offset = wrist.y - thumb_tip.y

    if curled_count >= 3 and thumb_extended:
        if vertical_offset > 0.08:
            return "THUMBS_UP", min(0.98, 0.7 + vertical_offset)
        if vertical_offset < -0.08:
            return "THUMBS_DOWN", min(0.98, 0.7 + abs(vertical_offset))

    if curled_count >= 3 and not thumb_extended:
        return "FIST", 0.85

    if curled_count == 0:
        return "OPEN_HAND", 0.9

    if not index_curled and middle_curled and ring_curled and pinky_curled:
        return "POINTING", 0.85

    if not index_curled and not middle_curled and ring_curled and pinky_curled:
        return "PEACE", 0.85

    return "OPEN_HAND", 0.55


# Human-readable name + emoji for every gesture token the classifier (or the
# scripted demo) can produce, so the UI never shows raw enum-style text.
GESTURE_DISPLAY = {
    "THUMBS_UP": ("👍", "Thumbs Up"),
    "THUMBS_DOWN": ("👎", "Thumbs Down"),
    "OPEN_HAND": ("🖐️", "Open Hand"),
    "FIST": ("✊", "Fist"),
    "POINTING": ("👉", "Pointing"),
    "PEACE": ("✌️", "Peace Sign"),
    "HELP": ("🆘", "Help"),
    "CHEST": ("🫀", "Chest"),
    "PAIN": ("⚡", "Pain"),
    "CANNOT_BREATHE": ("🫁", "Cannot Breathe"),
    None: ("🤚", "No Sign Detected"),
}


def gesture_display(token):
    if token in GESTURE_DISPLAY:
        return GESTURE_DISPLAY[token]
    return "🖐️", token.replace("_", " ").title() if token else "No Sign Detected"


class GlossBuffer:
    def __init__(self, window_size=GLOSS_WINDOW_SIZE, stability=GLOSS_STABILITY_THRESHOLD):
        self.window = deque(maxlen=window_size)
        self.stability = stability
        self.committed = deque(maxlen=30)

    def push(self, token, confidence):
        self.window.append((token, confidence))
        if len(self.window) < self.stability:
            return None
        recent = [t for t, _ in self.window]
        if recent.count(recent[-1]) >= self.stability:
            if not self.committed or self.committed[-1] != recent[-1]:
                self.committed.append(recent[-1])
                return recent[-1]
        return None

    def sentence(self):
        return " ".join(self.committed) if self.committed else ""

    def clear(self):
        self.window.clear()
        self.committed.clear()


# Urgency levels the triage suggestion is allowed to use — kept to a small,
# fixed vocabulary so the UI badge coloring stays predictable.
URGENCY_LEVELS = {"LOW", "MEDIUM", "HIGH", "UNKNOWN"}


def _fallback_result(gloss_sentence: str, note: str = "") -> dict:
    return {
        "translation": f"Raw gloss: {gloss_sentence}" if gloss_sentence else "Awaiting sign input...",
        "likely_category": "Unavailable",
        "urgency": "UNKNOWN",
        "note": note,
    }


def call_llm_agent(gloss_sentence: str) -> dict:
    """
    Returns a dict with:
      - translation: literal, natural-language rendering of what the patient signed
      - likely_category: a broad symptom *category* (e.g. "Respiratory", "Cardiac",
        "Pain", "Allergic reaction", "Unclear") — NOT a diagnosis
      - urgency: LOW / MEDIUM / HIGH / UNKNOWN — a triage-priority suggestion only
      - note: always includes a disclaimer that this requires clinician confirmation
    This is decision-support only. It never states or implies a medical diagnosis.
    """
    if not gloss_sentence:
        return _fallback_result(gloss_sentence)
    if not LLM_AVAILABLE:
        return _fallback_result(gloss_sentence, "LLM offline — set ANTHROPIC_API_KEY")

    try:
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=250,
            system=(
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
            ),
            messages=[{"role": "user", "content": f"Gloss sequence: {gloss_sentence}"}],
        )
        raw = resp.content[0].text.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)

        urgency = str(data.get("urgency", "UNKNOWN")).upper()
        if urgency not in URGENCY_LEVELS:
            urgency = "UNKNOWN"

        return {
            "translation": data.get("translation", f"Raw gloss: {gloss_sentence}"),
            "likely_category": data.get("likely_category", "Unclear"),
            "urgency": urgency,
            "note": data.get("note", "Requires clinician confirmation — not a diagnosis."),
        }
    except Exception as e:
        return _fallback_result(gloss_sentence, f"LLM error: {e}")


def check_safety_flags(text: str):
    text_up = text.upper()
    return [kw for kw in SAFETY_KEYWORDS if kw.replace("_", " ") in text_up.replace("_", " ")]


def speak(text: str):
    if not TTS_AVAILABLE or not text:
        return
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass


st.set_page_config(page_title="SignBridge AI | Clinical Console", layout="wide", page_icon="🩺")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

defaults = {
    "running": False, "gloss_buffer": GlossBuffer(),
    "translation": "Awaiting sign input...", "last_llm_call": 0.0,
    "audio_on": False, "confidence": 0.0,
    "triage": {"likely_category": "—", "urgency": "UNKNOWN", "note": ""},
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown(
    '''<div class="hero glass">
        <span class="badge">HACKATHON DEMO</span><span class="badge">ER / CLINICAL USE CASE</span>
        <h1>🩺 SignBridge AI</h1>
        <p>Real-time sign language → speech translation for patients who are Deaf or
        non-verbal in emergency rooms — closing the communication gap when every second matters.</p>
    </div>''',
    unsafe_allow_html=True,
)

st.markdown(
    '''<div class="ps-row">
        <div class="ps-card ps-problem glass">
            <h5>⚠ The Problem</h5>
            <p>Deaf and non-verbal patients arriving at an ER often have no fast way to
            tell staff what's wrong. Writing takes time, interpreters aren't always
            available at 3am, and every minute of delay in a real emergency matters.</p>
        </div>
        <div class="ps-card ps-solution glass">
            <h5>✓ Our Solution</h5>
            <p>A camera reads the patient's hand signs in real time, Claude translates
            the sign sequence into one clear sentence, urgent keywords are flagged
            automatically, and the message is spoken aloud to staff — all within seconds.</p>
        </div>
    </div>''',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Controls")
    demo_mode = st.toggle("🎬 Demo Mode (no camera needed)", value=True,
                           help="Runs a scripted patient scenario automatically. Use this for stage demos.")
    start = st.toggle("Start Camera", value=False, disabled=demo_mode)
    st.session_state.audio_on = st.toggle("Enable Audio Output", value=st.session_state.audio_on)
    llm_enabled = st.toggle("Enable Claude Translation", value=True, disabled=not LLM_AVAILABLE)
    if not LLM_AVAILABLE:
        st.caption("Set ANTHROPIC_API_KEY to enable live AI translation.")
    if not TTS_AVAILABLE:
        st.caption("pyttsx3 not installed — voice output disabled.")
    if st.button("🔄 Clear Buffer / Replay Demo"):
        st.session_state.gloss_buffer.clear()
        st.session_state.translation = "Awaiting sign input..."
        st.session_state.triage = {"likely_category": "—", "urgency": "UNKNOWN", "note": ""}
        st.session_state.last_llm_call = 0.0

    with st.expander("ℹ️ About this project"):
        st.markdown(
            "**Problem:** Deaf/non-verbal patients in the ER often can't communicate "
            "urgent symptoms fast enough, causing dangerous delays.\n\n"
            "**Solution:** SignBridge AI reads hand gestures via computer vision, "
            "builds a gloss (sign token) sequence, then uses Claude to translate it "
            "into a clear clinical sentence — spoken aloud to staff instantly."
        )

left, right = st.columns([0.6, 0.4])

with left:
    st.markdown(
        '<div class="card glass"><h4>Live Camera Feed</h4>'
        '<p class="card-caption">Watches the patient\'s hand and shows exactly what sign the AI currently sees, in real time.</p>',
        unsafe_allow_html=True,
    )
    frame_placeholder = st.empty()
    detected_sign_placeholder = st.empty()
    status_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown(
        '<div class="card glass"><h4>Gloss Buffer</h4>'
        '<p class="card-caption">The stabilized sequence of recognized signs — like a rough transcript building toward a full message.</p>',
        unsafe_allow_html=True,
    )
    gloss_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="card glass"><h4>Clinical Translation (Claude)</h4>'
        '<p class="card-caption">AI rewrites the sign sequence into one clear sentence a nurse can read at a glance.</p>',
        unsafe_allow_html=True,
    )
    translation_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="card glass"><h4>AI Triage Suggestion</h4>'
        '<p class="card-caption">Suggests how urgently a clinician should respond. Assistive only — never a diagnosis.</p>',
        unsafe_allow_html=True,
    )
    triage_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="card glass"><h4>Confidence</h4>'
        '<p class="card-caption">How sure the system is about the sign it just recognized.</p>',
        unsafe_allow_html=True,
    )
    confidence_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="card glass"><h4>Safety Guardrails</h4>'
        '<p class="card-caption">Automatically flags critical words like PAIN or CANNOT BREATHE so they\'re never missed.</p>',
        unsafe_allow_html=True,
    )
    alert_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)


def render_detected_sign(token, conf):
    emoji, label = gesture_display(token)
    pct = int(conf * 100)
    detected_sign_placeholder.markdown(
        f'''<div class="detected-sign">
                <span class="emoji">{emoji}</span>
                <span>{label}</span>
                <span class="conf">{pct}% match</span>
            </div>''',
        unsafe_allow_html=True,
    )


def render_gloss(buffer: GlossBuffer):
    tokens = list(buffer.committed)
    html = ('<span class="no-alert">No gestures committed yet.</span>' if not tokens
            else "".join(f'<span class="gloss-token">{t}</span>' for t in tokens))
    gloss_placeholder.markdown(html, unsafe_allow_html=True)


def render_translation(text: str):
    translation_placeholder.markdown(f'<div class="translation-box">{text}</div>', unsafe_allow_html=True)


def render_confidence(conf: float):
    pct = int(conf * 100)
    confidence_placeholder.markdown(
        f'''<div class="confidence-track"><div class="confidence-fill" style="width:{pct}%;"></div></div>
            <div style="font-size:12px; color:{COLORS['muted']}; margin-top:6px;">{pct}% confidence</div>''',
        unsafe_allow_html=True,
    )


def render_alerts(flags):
    if not flags:
        alert_placeholder.markdown('<span class="no-alert">No critical terms detected.</span>', unsafe_allow_html=True)
    else:
        alert_placeholder.markdown(
            "".join(f'<span class="alert-badge">⚠ {f}</span>' for f in flags), unsafe_allow_html=True
        )


def render_triage(triage: dict):
    urgency = triage.get("urgency", "UNKNOWN")
    category = triage.get("likely_category", "—")
    note = triage.get("note", "")
    triage_placeholder.markdown(
        f'''<div class="triage-box">
                <div class="triage-row">
                    <span class="triage-label">CATEGORY</span>
                    <span class="triage-category">{category}</span>
                </div>
                <div class="triage-row">
                    <span class="triage-label">URGENCY</span>
                    <span class="urgency-badge urgency-{urgency}">{urgency}</span>
                </div>
                <div class="triage-disclaimer">⚠ Assistive suggestion only — {note or "Requires clinician confirmation. Not a diagnosis."}</div>
            </div>''',
        unsafe_allow_html=True,
    )


def apply_llm_translation(sentence: str):
    """Calls Claude once, updates translation + triage state, renders both cards,
    and speaks the result if audio is on. Returns the translation text for reuse."""
    result = call_llm_agent(sentence)
    st.session_state.translation = result["translation"]
    st.session_state.triage = {
        "likely_category": result["likely_category"],
        "urgency": result["urgency"],
        "note": result["note"],
    }
    render_translation(st.session_state.translation)
    render_triage(st.session_state.triage)
    render_alerts(check_safety_flags(st.session_state.translation))
    if st.session_state.audio_on:
        speak(st.session_state.translation)
    return st.session_state.translation


def render_status(mode_label, mode_cls, hand_detected, fps):
    hand_cls = "pill-on" if hand_detected else "pill-off"
    status_placeholder.markdown(
        f'''<div class="status-row">
                <div class="status-pill {mode_cls}">{mode_label}</div>
                <div class="status-pill {hand_cls}">HAND {"● DETECTED" if hand_detected else "○ NONE"}</div>
                <div class="status-pill pill-on">FPS {fps:.0f}</div>
            </div>''',
        unsafe_allow_html=True,
    )


render_gloss(st.session_state.gloss_buffer)
render_translation(st.session_state.translation)
render_triage(st.session_state.triage)
render_confidence(st.session_state.confidence)
render_alerts(check_safety_flags(st.session_state.translation))
render_status("IDLE", "pill-off", False, 0)
render_detected_sign(None, 0.0)
frame_placeholder.markdown(
    '<div class="camera-placeholder">Toggle Demo Mode or Start Camera in the sidebar to begin.</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# DEMO MODE — runs once per script execution, no reruns, no flicker.
# ----------------------------------------------------------------------------
def run_demo_loop():
    frame_placeholder.markdown(
        '<div class="camera-placeholder">🎬 Demo Mode active — simulating patient signing<br>'
        '(no physical camera in use)</div>',
        unsafe_allow_html=True,
    )
    last_llm_call = st.session_state.last_llm_call

    for token in DEMO_SCRIPT:
        for tick in range(DEMO_HOLD_TICKS):
            conf = 0.86 + 0.1 * np.sin(tick / 3.0)
            st.session_state.confidence = max(0.0, min(0.99, conf))
            st.session_state.gloss_buffer.push(token, st.session_state.confidence)

            render_status("🎬 DEMO MODE", "pill-demo", True, 24)
            render_detected_sign(token, st.session_state.confidence)
            render_gloss(st.session_state.gloss_buffer)
            render_confidence(st.session_state.confidence)

            now = time.time()
            if llm_enabled and (now - last_llm_call) > LLM_TRIGGER_INTERVAL:
                sentence = st.session_state.gloss_buffer.sentence()
                if sentence:
                    apply_llm_translation(sentence)
                last_llm_call = now

            time.sleep(DEMO_TICK_SECONDS)

    # Final, complete translation once the whole scenario has been signed.
    final_sentence = st.session_state.gloss_buffer.sentence()
    if llm_enabled and final_sentence:
        apply_llm_translation(final_sentence)
    st.session_state.last_llm_call = time.time()

    render_status("🎬 SCENARIO COMPLETE", "pill-demo", True, 0)


# ----------------------------------------------------------------------------
# REAL CAMERA MODE
# ----------------------------------------------------------------------------
def run_camera_loop():
    landmarker = load_hand_landmarker()
    cap = cv2.VideoCapture(0)
    prev_time = time.time()
    if not cap.isOpened():
        st.error("Camera not accessible. Check device permissions / index, or switch to Demo Mode.")
        return
    try:
        while start and not demo_mode:
            ok, frame = cap.read()
            if not ok:
                st.warning("Frame capture failed.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

            hand_detected = bool(result.hand_landmarks)
            if hand_detected:
                token, conf = classify_gesture(result.hand_landmarks)
                st.session_state.confidence = conf
                st.session_state.gloss_buffer.push(token, conf)
            else:
                token, conf = None, 0.0
                st.session_state.confidence = 0.0

            frame = draw_landmarks(frame, result)
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            render_status("📷 LIVE CAMERA", "pill-on", hand_detected, fps)
            render_detected_sign(token, conf)
            render_gloss(st.session_state.gloss_buffer)
            render_confidence(st.session_state.confidence)

            if llm_enabled and (now - st.session_state.last_llm_call) > LLM_TRIGGER_INTERVAL:
                sentence = st.session_state.gloss_buffer.sentence()
                if sentence:
                    apply_llm_translation(sentence)
                st.session_state.last_llm_call = now
            time.sleep(0.01)
    finally:
        cap.release()


if demo_mode:
    run_demo_loop()
elif start:
    run_camera_loop()

st.markdown('<div class="footer-note">SignBridge AI — Team Code Musketeers · Built for accessible emergency care</div>', unsafe_allow_html=True)
