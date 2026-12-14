"""Export frame-indexed pulses from the xx Desires pipeline. Run in the xx environment."""
import argparse
from pathlib import Path

import numpy as np

from xx.common.column_store import ColumnStoreReader
from xx.stages.lib.vt2_helpers import get_desire


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('pipeline')
  parser.add_argument('route')
  parser.add_argument('output', type=Path)
  parser.add_argument('segments', nargs='+', type=int)
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  for segment in args.segments:
    name = args.route.replace('/', '|')
    store = ColumnStoreReader(f'{args.pipeline.rstrip("/")}/Desires/{name}/{segment}')
    commands = np.asarray(store['commands'])
    pulse = get_desire(commands)[2]
    np.savez(args.output / f'{segment}.labels.npz', pulse=pulse, commands=commands, t=store['t'])
    print(segment, np.argwhere(pulse).tolist())
