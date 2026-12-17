"""Paths and settings."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
RAW = ROOT / "data" / "raw" / "All_Beauty.jsonl"
DATA = ROOT / "data"
CACHE_DIR = ROOT / ".cache"
REPORTS = ROOT / "reports"
EXPORTS = ROOT / "exports"
SEED = 7
N_SAMPLE = 6000
N_GOLD = 200
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

ASPECTS = {
    "scent": "smell, fragrance, odour of the product",
    "effectiveness": "whether it works / does its job / visible results",
    "texture": "consistency, feel, greasiness, how it applies",
    "skin_hair_reaction": "irritation, breakouts, allergy, burning, dryness caused by the product",
    "packaging": "bottle, pump, container, leaks, broken on arrival, packaging design",
    "value": "price, worth the money, cheap/expensive",
    "quality_durability": "build quality, how long it lasts, falls apart, longevity of wear",
    "delivery": "shipping, arrival time, wrong item, seller service",
    "authenticity": "fake, counterfeit, expired, not genuine, used item",
    "size_quantity": "amount, size smaller/larger than expected",
    "ease_of_use": "easy/hard to use, apply, instructions",
    "appearance": "colour, look, shade, design of the product itself",
}
SENTIMENTS = ("positive", "negative", "mixed")
