import asyncio
import json
import logging
from typing import Any

import capnp

from openpilot.cereal import messaging

DEVELOPER_MODE_INTERVAL = 0.01  # 100Hz
DEFAULT_INTERVAL = 0.2  # 5Hz


class CerealOutgoingMessageProxy:
  def __init__(self, services: list[str], enabled: bool = True, raw: bool = False, developer_mode: bool = False):
    self.logger = logging.getLogger("webrtcd")
    self.services = list(services)
    self.raw = raw
    self.developer_mode = developer_mode
    if raw:
      self.socks = [messaging.sub_sock(s) for s in self.services]
    else:
      self.sm = messaging.SubMaster(self.services)
    self.channels = []
    self._enabled = enabled

  def add_channel(self, channel):
    self.channels.append(channel)

  def enable(self, enable: bool):
    self._enabled = enable

  def set_developer_mode(self, developer_mode: bool):
    self.developer_mode = developer_mode

  @property
  def interval(self) -> float:
    # raw forwards every message (used by the bridge tool), so it always drains at full rate.
    # json only sends the latest message per service each tick, so the tick rate is the send rate
    return DEVELOPER_MODE_INTERVAL if self.raw or self.developer_mode else DEFAULT_INTERVAL

  def to_json(self, msg_content: Any):
    if isinstance(msg_content, capnp._DynamicStructReader):
      msg_dict = msg_content.to_dict()
    elif isinstance(msg_content, capnp._DynamicListReader):
      msg_dict = [self.to_json(msg) for msg in msg_content]
    elif isinstance(msg_content, bytes):
      msg_dict = msg_content.decode()
    else:
      msg_dict = msg_content

    return msg_dict

  def update_raw(self):
    for sock in self.socks:
      for dat in messaging.drain_sock_raw(sock):
        for channel in self.channels:
          if channel.is_open() and len(dat) <= channel.max_message_size():
            channel.send(dat)

  def update(self):
    if self.raw:
      self.update_raw()
      return

    # this is blocking in async context...
    self.sm.update(0)
    for service, updated in self.sm.updated.items():
      if not updated:
        continue
      msg_dict = self.to_json(self.sm[service])
      mono_time, valid = self.sm.logMonoTime[service], self.sm.valid[service]
      outgoing_msg = {"type": service, "logMonoTime": mono_time, "valid": valid, "data": msg_dict}
      encoded_msg = json.dumps(outgoing_msg).encode()
      for channel in self.channels:
        if not channel.is_open():
          continue
        channel.send(encoded_msg)

  async def run(self):
    while True:
      if not self._enabled:
        await asyncio.sleep(DEVELOPER_MODE_INTERVAL)
        continue
      try:
        self.update()
      except Exception:
        self.logger.exception("Cereal outgoing proxy failure")
      await asyncio.sleep(self.interval)


class CerealIncomingMessageProxy:
  def __init__(self, pm: messaging.PubMaster):
    self.pm = pm

  def send(self, message: bytes | str):
    msg_json = json.loads(message)
    msg_type, msg_data = msg_json["type"], msg_json["data"]
    size = None
    if not isinstance(msg_data, dict):
      size = len(msg_data)

    msg = messaging.new_message(msg_type, size=size)
    setattr(msg, msg_type, msg_data)
    self.pm.send(msg_type, msg)


class DynamicPubMaster(messaging.PubMaster):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.lock = asyncio.Lock()

  async def add_services_if_needed(self, services):
    async with self.lock:
      for service in services:
        if service not in self.sock:
          self.sock[service] = messaging.pub_sock(service)


class CerealEventChannel:
  """the "cereal" data channel: each message of services as it's logged, one capnp Event per message. While the
  channel's backed up (a send that had to queue), the rest of that poll's messages are dropped"""
  def __init__(self, channel, services: list[str]):
    self.channel = channel
    self.socks = [messaging.sub_sock(s) for s in services]

  async def run(self):
    while True:
      sending = self.channel.is_open()
      for sock in self.socks:
        while (dat := sock.receive(non_blocking=True)) is not None:
          sending = sending and self.channel.send(dat)
      await asyncio.sleep(0.01)
