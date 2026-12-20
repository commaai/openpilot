"""The model card ships with the model: it names a head the V4 switch selects and carries that head's weights id, so a card can not
stay on after its weights change. It stays short: the sections in card.SECTIONS, a few short lines each, and no line says what the
summary or another line already says. A missing or bad card loads as None."""
import itertools
import json
import re

from openpilot.selfdrive.modeld.parallax.heads import card, head, v4

def phrases(text: str) -> set[tuple[str, str]]:
  """Each two words in a row, with one of 4 or more letters ("own motion", not "for a"): lines that share one say the same thing"""
  words = re.findall(r"[a-z0-9']+", text.lower())
  return {pair for pair in itertools.pairwise(words) if max(len(word) for word in pair) >= 4}


def test_shipped_card_is_for_a_shipped_head():
  shipped = card.load()
  assert shipped is not None, "model card missing or not valid: see card.valid for the format"
  weights = {head.NAME: head.SHA256, v4.NAME: json.loads(v4.MANIFEST.read_text())["sha256"]}
  assert shipped["name"] in weights, f"model card names {shipped['name']}, not one of {list(weights)}"
  assert len(shipped["id"]) == 12 and weights[shipped["name"]].startswith(shipped["id"]), "model card id is not this head's weights"
  assert len(shipped["sections"]) > 0


def test_shipped_card_does_not_repeat():
  shipped = card.load()
  lines = [shipped["summary"]] + [item for section in shipped["sections"] for item in section["items"]]
  for a, b in itertools.combinations(lines, 2):
    assert not (phrases(a) & phrases(b)), f"model card lines repeat each other: {a!r} and {b!r}"


def test_repeat_check():
  # the V4.1.0 card before this format said its new input twice
  assert phrases("No longer reads the car's own motion.") & phrases("Predicts its own motion from vision.")
  assert not (phrases("More go than you at stop lines") & phrases("Creeps more at stops"))
  assert not (phrases("Late or soft braking for a lead") & phrases("No reaction to pedestrians"))


def test_missing_or_bad_card(tmp_path):
  path = tmp_path / "model_card.json"
  assert card.load(path) is None
  path.write_text("{not json")
  assert card.load(path) is None
  path.write_bytes(b"\xff\xfe")
  assert card.load(path) is None

  good = {"name": "V0", "id": "0123456789ab", "date": "2026-01-01", "summary": "s",
          "sections": [{"title": "better", "items": ["a"] * card.MAX_ITEMS}, {"title": "watch for", "items": ["b" * card.MAX_ITEM_CHARS]}]}
  path.write_text(json.dumps(good))
  assert card.load(path) == good
  bad_cards = [[], dict(good, name=""), dict(good, id=1), {k: v for k, v in good.items() if k != "summary"}, dict(good, sections={}),
               dict(good, sections=[{"title": "better"}]), dict(good, sections=[{"title": "better", "items": [""]}]),
               dict(good, sections=[{"title": "", "items": ["a"]}]), dict(good, sections=["a"]),
               # the format: only the known sections, each once, a few short lines, a short summary
               dict(good, sections=[{"title": "new", "items": ["a"]}]), dict(good, sections=[{"title": "worse", "items": []}]),
               dict(good, sections=[{"title": "worse", "items": ["a"] * (card.MAX_ITEMS + 1)}]),
               dict(good, sections=[{"title": "worse", "items": ["a" * (card.MAX_ITEM_CHARS + 1)]}]),
               dict(good, sections=[{"title": "worse", "items": ["a"]}, {"title": "worse", "items": ["b"]}]),
               dict(good, summary="s" * (card.MAX_SUMMARY_CHARS + 1))]
  for bad in bad_cards:
    path.write_text(json.dumps(bad))
    assert card.load(path) is None, bad
