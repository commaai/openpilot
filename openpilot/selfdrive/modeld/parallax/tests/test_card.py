"""The model card ships with the model: it names a head the V4 switch selects and carries that head's weights id, so a card can not
stay on after its weights change. A missing or bad card loads as None."""
import json

from openpilot.selfdrive.modeld.parallax.heads import card, head, v4


def test_shipped_card_is_for_a_shipped_head():
  shipped = card.load()
  assert shipped is not None
  weights = {head.NAME: head.SHA256, v4.NAME: json.loads(v4.MANIFEST.read_text())["sha256"]}
  assert shipped["name"] in weights, f"model card names {shipped['name']}, not one of {list(weights)}"
  assert len(shipped["id"]) == 12 and weights[shipped["name"]].startswith(shipped["id"]), "model card id is not this head's weights"
  assert len(shipped["sections"]) > 0 and all(len(section["items"]) > 0 for section in shipped["sections"])


def test_missing_or_bad_card(tmp_path):
  path = tmp_path / "model_card.json"
  assert card.load(path) is None
  path.write_text("{not json")
  assert card.load(path) is None
  path.write_bytes(b"\xff\xfe")
  assert card.load(path) is None

  good = {"name": "V0", "id": "0123456789ab", "date": "2026-01-01", "summary": "s", "sections": [{"title": "new", "items": ["a"]}]}
  path.write_text(json.dumps(good))
  assert card.load(path) == good
  bad_cards = [[], dict(good, name=""), dict(good, id=1), {k: v for k, v in good.items() if k != "summary"}, dict(good, sections={}),
               dict(good, sections=[{"title": "new"}]), dict(good, sections=[{"title": "new", "items": [""]}]),
               dict(good, sections=[{"title": "", "items": ["a"]}]), dict(good, sections=["a"])]
  for bad in bad_cards:
    path.write_text(json.dumps(bad))
    assert card.load(path) is None, bad
