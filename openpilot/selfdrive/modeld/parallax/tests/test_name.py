"""The head name on the home screen (heads.head.NAME) is the version in the README title and the head's docstring: a new head must
change all three."""
from pathlib import Path

from openpilot.selfdrive.modeld.parallax.heads import head

README = Path(__file__).resolve().parents[1] / "README.md"


def test_name_matches_readme_and_docstring():
  title = README.read_text().splitlines()[0]
  assert title == f"# Parallax Personal {head.NAME}", f"README title {title!r} does not match heads.head.NAME {head.NAME!r}"
  assert head.__doc__.startswith(f"Parallax Personal {head.NAME}."), f"heads/head.py docstring does not start with {head.NAME}"
  assert head.Head.name == head.NAME
