#!/usr/bin/env bash

export PASSIVE="0"
export NOBOARD="1"
export SIMULATION="1"
export SKIP_FW_QUERY="1"
export FINGERPRINT="HONDA_CIVIC_2022"

export BLOCK="${BLOCK},camerad,loggerd,encoderd,micd,logmessaged,manage_athenad"
if [[ "$CI" ]]; then
  # TODO: offscreen UI should work
  export BLOCK="${BLOCK},ui"
fi

python3 -c '
from openpilot.common.params import Params
from openpilot.selfdrive.test.helpers import set_params_enabled

set_params_enabled()
# SimulatedSensors publishes u-blox fixes on gpsLocationExternal.
Params().put_bool("UbloxAvailable", True, block=True)
'

SCRIPT_DIR=$(dirname "$0")
OPENPILOT_DIR=$SCRIPT_DIR/../../

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd )"
cd "$OPENPILOT_DIR/system/manager" && exec ./manager.py
