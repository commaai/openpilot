"""The model card (model_card.json): a short note on what changed in the shipped model, written with each new model. The UI shows it
once on the home screen, and in the model settings. id is the first 12 hex digits of the weights' SHA-256."""
import json
from pathlib import Path

from openpilot.common.swaglog import cloudlog

CARD = Path(__file__).with_name("model_card.json")
TEXT_KEYS = ("name", "id", "date", "summary")


def _text(value) -> bool:
  return isinstance(value, str) and len(value) > 0


def _valid_section(section) -> bool:
  return (isinstance(section, dict) and _text(section.get("title")) and isinstance(section.get("items"), list)
          and all(_text(item) for item in section["items"]))


def valid(card) -> bool:
  return (isinstance(card, dict) and all(_text(card.get(key)) for key in TEXT_KEYS) and isinstance(card.get("sections"), list)
          and all(_valid_section(section) for section in card["sections"]))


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
