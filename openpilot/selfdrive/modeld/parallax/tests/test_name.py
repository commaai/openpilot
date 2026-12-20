"""The head name on the home screen (heads.head.NAME) is the version in the README title and the head's docstring: a new head must
change all three."""
from pathlib import Path

from openpilot.selfdrive.modeld.parallax.heads import head, v4
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages

README = Path(__file__).resolve().parents[1] / "README.md"


def test_every_head_has_name_and_description():
  # the model settings show both for each head the V4 switch selects between
  for module, cls in ((head, head.Head), (v4, v4.V4Head)):
    assert isinstance(module.NAME, str) and len(module.NAME) > 0, f"{module.__name__} has no NAME"
    assert isinstance(module.DESCRIPTION, str) and len(module.DESCRIPTION.strip()) > 0, f"{module.__name__} has no DESCRIPTION"
    assert cls.name == module.NAME


def test_name_matches_readme_and_docstring():
  title = README.read_text().splitlines()[0]
  assert title == f"# Parallax Personal {head.NAME}", f"README title {title!r} does not match heads.head.NAME {head.NAME!r}"
  assert head.__doc__.startswith(f"Parallax Personal {head.NAME}."), f"heads/head.py docstring does not start with {head.NAME}"
  assert head.Head.name == head.NAME


def test_head_name_in_every_model_message():
  # the log tells which head ran on each frame, from the first frame of the drive (also during warm-up)
  messages = [model.modelV2 for model, _ in simulated_messages()]
  assert len(messages) > 0 and all(m.parallaxHead == head.NAME for m in messages)
  # the stock model: no head name
  assert all(model.modelV2.parallaxHead == "" for model, _ in simulated_messages(parallax=False))
