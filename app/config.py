"""Central configuration. Everything tunable lives here or in environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env into the environment (variables already set win).
    Keeps API keys out of the code and out of every new terminal. .env is git-ignored."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")

DATA_XLSX = Path(os.getenv("MARICO_XLSX", ROOT / "data" / "Marico_Synthetic_Data.xlsx"))
DB_PATH = Path(os.getenv("MARICO_DB", ROOT / "data" / "marico.db"))
OUTPUT_DIR = Path(os.getenv("MARICO_OUTPUT", ROOT / "outputs"))

# LLM settings. Opus 5.5 is the default; set MARICO_MODEL to change it (e.g. a faster
# model for lower voice latency). Effort "low" keeps voice turns quick: chat-style turns
# rarely gain from deeper thinking, and correctness is enforced by the tools, not the model.
MODEL = os.getenv("MARICO_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("MARICO_EFFORT", "low")
GEMINI_MODEL = os.getenv("MARICO_GEMINI_MODEL", "gemini-3.1-flash-lite")  # fastest on free tier (speed test 8 Dec)
# Gemini thinking depth: MINIMAL | LOW | MEDIUM | HIGH. Lower = faster replies; the business rules are
# enforced by the tools, so the model rarely needs deep thinking on a phone turn.
GEMINI_THINKING = os.getenv("MARICO_GEMINI_THINKING", "LOW").upper()
# Used for one request when the main model answers 503 "overloaded" (common on the free tier at peak hours).
GEMINI_FALLBACK_MODEL = os.getenv("MARICO_GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
SIM_MODEL = os.getenv("MARICO_SIM_MODEL", MODEL)  # retailer simulator in the test harness
MAX_TOKENS = int(os.getenv("MARICO_MAX_TOKENS", "8000"))
MAX_TOOL_ROUNDS = 8  # safety cap on tool calls within one retailer turn
MAX_PLAUSIBLE_QTY = 60  # above max(this, 5 x last order) a quantity is read back before it is added

# Business rules
DUE_THRESHOLD = 0.8            # call / recommend when days_since >= 0.8 x purchase frequency
HIGH_VALUE_MULTIPLE = 3.0      # order value above 3x typical -> explicit re-confirmation + flag
MAX_UNCLEAR_TURNS = 2          # after this many low-confidence turns, offer callback / human
STT_LOW_CONFIDENCE = 0.55
SEGMENT_WEIGHT = {"High": 1.0, "Medium": 0.8, "Low": 0.6, "Rural / Semi-urban": 0.7}

# Language name (as in the dataset) -> BCP-47 locale for browser STT/TTS
LANG_CODES = {
    "Hindi": "hi-IN", "English": "en-IN", "Tamil": "ta-IN", "Gujarati": "gu-IN",
    "Marathi": "mr-IN", "Telugu": "te-IN", "Kannada": "kn-IN", "Malayalam": "ml-IN",
    "Bengali": "bn-IN", "Odia": "or-IN", "Assamese": "as-IN",
}
CODE_TO_LANG = {v: k for k, v in LANG_CODES.items()}

# Pre-written latency fillers, played the moment a slow tool starts (§8.4b of the plan).
FILLERS = {
    "hi-IN": ["Ji, ek second, check kar raha hoon…", "Bas ek pal, stock dekh raha hoon…", "Haan ji, abhi dekhta hoon…"],
    "en-IN": ["One moment, let me check that…", "Just a second, checking stock…", "Sure, let me look that up…"],
    "ta-IN": ["Oru nimisham, check panren…", "Konjam neram, stock paakuren…"],
    "gu-IN": ["Ek minute, check karu chhu…"],
    "mr-IN": ["Ek minute, check karto…"],
    "te-IN": ["Oka nimisham, check chestunnanu…"],
    "kn-IN": ["Ondu nimisha, check maadtini…"],
    "ml-IN": ["Oru nimisham, nokkatte…"],
    "bn-IN": ["Ek minute, dekhchhi…"],
    "or-IN": ["Gote minute, dekhuchhi…"],
    "as-IN": ["Ek minute, saisu…"],
}
# Spoken if the model ends the call without saying goodbye itself.
GOODBYES = {
    "hi-IN": {"order": "Dhanyavaad ji! Aapka order confirm ho gaya hai, delivery aapke distributor se hogi. Namaste!",
              "none": "Dhanyavaad ji, samay dene ke liye shukriya. Namaste!"},
    "en-IN": {"order": "Thank you! Your order is confirmed and will be delivered through your distributor. Goodbye!",
              "none": "Thank you for your time. Goodbye!"},
}
SLOW_TOOLS = {"check_stock", "get_recommendations", "search_products", "confirm_identity"}
