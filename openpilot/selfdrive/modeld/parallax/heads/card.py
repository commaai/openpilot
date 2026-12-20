"""The model card (model_card.json): a short note on what changed in the shipped model, written with each new model. The UI shows it
once on the home screen, and in the model settings. id is the first 12 hex digits of the weights' SHA-256. What is new goes in the
summary. Each section is one page of a few short lines, so the card fits on five pages."""
import json
from pathlib import Path

from openpilot.common.swaglog import cloudlog

CARD = Path(__file__).with_name("model_card.json")
TEXT_KEYS = ("name", "id", "date", "summary")
SECTIONS = ("better", "worse", "watch for")
MAX_ITEMS = 4  # lines on one page
MAX_ITEM_CHARS = 34  # one line on the page
MAX_SUMMARY_CHARS = 90  # three lines on the first page


def _text(value, max_chars: int) -> bool:
  return isinstance(value, str) and 0 < len(value) <= max_chars


def _valid_section(section) -> bool:
  return (isinstance(section, dict) and section.get("title") in SECTIONS and isinstance(section.get("items"), list)
          and 0 < len(section["items"]) <= MAX_ITEMS and all(_text(item, MAX_ITEM_CHARS) for item in section["items"]))


def valid(card) -> bool:
  if not isinstance(card, dict) or not all(_text(card.get(key), MAX_SUMMARY_CHARS) for key in TEXT_KEYS):
    return False
  sections = card.get("sections")
  return (isinstance(sections, list) and all(_valid_section(section) for section in sections)
          and len({section["title"] for section in sections}) == len(sections))


def load(path: Path = CARD) -> dict | None:
  """The card, or None if the file is missing or is not a valid card"""
  try:
    card = json.loads(path.read_text())
  except (OSError, ValueError) as e:
    cloudlog.warning(f"model card not loaded: {e}")
    return None
  if not valid(card):
    cloudlog.warning(f"model card not valid: {path}")
    return None
  return card
