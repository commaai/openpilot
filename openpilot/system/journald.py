#!/usr/bin/env python3
import datetime
import json
import re
import subprocess

import openpilot.cereal.messaging as messaging

# written by rsyslog, see its config in AGNOS: <time> <severity> <tag>[<pid>]: <message>
LINE = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+[+-]\d\d:\d\d) (\d) (\S*?)(?:\[(\d{1,7})\])?:? (.*)")


def main():
  pm = messaging.PubMaster(['operatingSystemLog'])
  proc = subprocess.Popen(['tail', '-F', '/var/log/messages'], stdout=subprocess.PIPE, text=True, errors='replace')
  assert proc.stdout is not None
  try:
    for line in proc.stdout:
      m = LINE.match(line)
      if m is None:
        continue
      time, priority, tag, pid, message = m.groups()

      msg = messaging.new_message('operatingSystemLog')
      entry = msg.operatingSystemLog
      entry.ts = int(datetime.datetime.fromisoformat(time).timestamp() * 1e6)
      entry.message = json.dumps({"MESSAGE": message, "SYSLOG_IDENTIFIER": tag})
      entry.priority = int(priority)
      entry.tag = tag
      if pid is not None:
        entry.pid = int(pid)

      pm.send('operatingSystemLog', msg)
  finally:
    proc.terminate()
    proc.wait()


if __name__ == '__main__':
  main()
