#!/usr/bin/env bash

if [[ -e .git && -f .lfsconfig ]]; then
  ./lfs.py pull --missing-only || exit 1
fi

exec ./launch_chffrplus.sh
