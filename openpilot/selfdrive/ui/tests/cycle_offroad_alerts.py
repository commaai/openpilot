#!/usr/bin/env python3
import os
import sys
import time
import json

from openpilot.common.basedir import BASEDIR
from openpilot.common.markdown import parse_markdown
from openpilot.common.params import Params
from openpilot.common.version import get_release_notes
from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert

if __name__ == "__main__":
  params = Params()

  with open(os.path.join(BASEDIR, "openpilot/selfdrive/selfdrived/alerts_offroad.json")) as f:
    offroad_alerts = json.load(f)

  t = 10 if len(sys.argv) < 2 else int(sys.argv[1])
  while True:
    print("setting alert update")
    params.put_bool("UpdateAvailable", True, block=True)
    params.put("UpdaterNewReleaseNotes", parse_markdown(get_release_notes()).encode(), block=True)

    time.sleep(t)
    params.put_bool("UpdateAvailable", False, block=True)

    # cycle through normal alerts
    for a in offroad_alerts:
      print("setting alert:", a)
      set_offroad_alert(a, True)
      time.sleep(t)
      set_offroad_alert(a, False)

    print("no alert")
    time.sleep(t)
