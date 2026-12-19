import hashlib
from pathlib import Path

HEADS = Path(__file__).resolve().parents[1]/'heads'
PASSING = ('BETTER', 'NOT_WORSE', 'GRANDFATHERED')


def test_head_weights_have_a_verdict():
  sha = hashlib.sha256((HEADS/'parallax_v2.npz').read_bytes()).hexdigest()
  rows = [line.split() for line in (HEADS/'VERDICTS.txt').read_text().splitlines() if line.strip() and not line.startswith('#')]
  match = [r for r in rows if r[0] == sha]
  assert len(match) > 0, f'head weights {sha[:12]} have no verdict in heads/VERDICTS.txt: run parallax-verdict'
  assert match[-1][4] in PASSING, f'head weights {sha[:12]} have verdict {match[-1][4]}'
