import asyncio
import base64
import datetime
import json
import logging
from collections.abc import Callable
from typing import Any

from openpilot.common.params import Params, UnknownKeyName

PARAMS_POLL_INTERVAL = 0.1  # 10Hz, same rate other services poll params at


def _to_json_value(value: Any) -> Any:
  if isinstance(value, bytes):
    return base64.b64encode(value).decode()
  if isinstance(value, datetime.datetime):
    return value.isoformat()
  return value


class ParamsReader:
  """
  Polls params a connector has subscribed to and sends their values over the datachannel when they change.

  client -> device: {"type": "paramsSubscribe", "data": {"keys": [...]}}
                    {"type": "paramsUnsubscribe", "data": {"keys": [...]}}
  device -> client: {"type": "params", "data": {key: value, ...}}  (current values on subscribe, then only changed keys)
  BYTES params are base64 encoded, TIME params are ISO 8601 strings, unset params are null.
  """
  def __init__(self, send: Callable[[str], None], params: Params | None = None):
    self.logger = logging.getLogger("webrtcd")
    self.params = params if params is not None else Params()
    self.send = send
    self.subscribed: dict[str, Any] = {}  # key -> last sent value

  def _read(self, key: str) -> Any:
    return self.params.get(key)

  def _send_values(self, values: dict[str, Any]):
    if values:
      self.send(json.dumps({"type": "params", "data": {k: _to_json_value(v) for k, v in values.items()}}))

  def subscribe(self, keys: list[str]):
    values = {}
    for key in keys:
      try:
        values[key] = self._read(key)
      except UnknownKeyName:
        self.logger.warning("Ignoring subscription to unknown param %s", key)
        continue
      self.subscribed[key] = values[key]
    self._send_values(values)

  def unsubscribe(self, keys: list[str]):
    for key in keys:
      self.subscribed.pop(key, None)

  def update(self):
    changed = {}
    for key, last in list(self.subscribed.items()):
      value = self._read(key)
      if value != last:
        self.subscribed[key] = changed[key] = value
    self._send_values(changed)

  async def run(self):
    while True:
      try:
        self.update()
      except Exception:
        self.logger.exception("Params reader failure")
      await asyncio.sleep(PARAMS_POLL_INTERVAL)
