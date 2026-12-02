"""The "files" data channel: a read-only view of the log root, so a browser can view the device's routes peer to peer.
Requests are JSON with an id, answered in order:
  {id, op: "list"}  -> {id, routes: [{name, segments: [{n, t, files: {name: size}}]}]} (t: newest mtime, unix s), in parts
                       of a few KB, {more: true} on all but the last; a route can go on in the next part
  {id, op: "read", path: "<route>--<n>/<file>" | "clips/<file>", offset?, length?}
                    -> {id, size}, binary chunks of the bytes each led by u32 id and u32 offset (little-endian), then
                       {id, done} or {id, error}. The reader acks what it has, {id, op: "ack", offset}, and at most WINDOW
                       bytes go unacked (the channel's buffered amount can't be read here)
  {id, op: "cancel"} stops a read, queued or under way
"""
import asyncio
import json
import os
import re
import struct

from openpilot.common.hardware.hw import Paths

CHUNK = 64 * 1024 - 8  # bytes per binary message, under its 8 byte header
WINDOW = 2 << 20       # bytes of a read sent ahead of the reader's acks
PART = 32 * 1024       # bytes of listing per message
SEGMENT = re.compile(r"(.+)--(\d+)")
PATH = re.compile(r"(?:[\w-]+--\d+|clips)/\w[\w.-]*")


def resolve(path) -> str:
  if not isinstance(path, str) or not PATH.fullmatch(path):
    raise ValueError("not a segment's or a clip's file")
  root = os.path.realpath(Paths.log_root())
  full = os.path.realpath(os.path.join(root, path))
  if os.path.dirname(os.path.dirname(full)) != root:
    raise ValueError("outside the log root")
  return full


def scan() -> list[dict]:
  routes: dict[str, list[dict]] = {}
  with os.scandir(Paths.log_root()) as entries:
    for entry in entries:
      m = SEGMENT.fullmatch(entry.name)
      if m is None or not entry.is_dir():
        continue
      files, t = {}, 0
      with os.scandir(entry.path) as segment:
        for f in segment:
          if f.name.startswith(".") or f.name.endswith(".lock") or not f.is_file():
            continue
          st = f.stat()
          files[f.name] = st.st_size
          t = max(t, int(st.st_mtime))
      routes.setdefault(m[1], []).append({"n": int(m[2]), "t": t, "files": files})
  return [{"name": name, "segments": sorted(routes[name], key=lambda s: s["n"])} for name in sorted(routes, reverse=True)]


class FilesChannel:
  # made on the asyncio loop, where libdatachannel calls on_message too
  def __init__(self, channel):
    self.channel = channel
    self.requests: asyncio.Queue[dict] = asyncio.Queue()
    self.cancelled: set[int] = set()
    self.reading, self.acked = 0, 0  # the read under way, and how far its reader has it
    self.ack = asyncio.Event()
    channel.on_message = self.receive
    self.task = asyncio.get_running_loop().create_task(self.run())

  def stop(self):
    self.task.cancel()

  def send(self, msg: dict):
    self.channel.send(json.dumps(msg))

  def receive(self, message):
    try:
      req = json.loads(message)
      req["id"] = int(req["id"])
    except (ValueError, KeyError, TypeError):
      return
    if req.get("op") == "ack":
      if req["id"] == self.reading:
        self.acked = max(self.acked, int(req.get("offset") or 0))
        self.ack.set()
    elif req.get("op") == "cancel":
      self.cancelled.add(req["id"])
      self.ack.set()
    else:
      self.requests.put_nowait(req)

  async def run(self):
    while True:
      req = await self.requests.get()
      rid = req["id"]
      try:
        if rid in self.cancelled:
          continue
        if req.get("op") == "list":
          await self.list(rid)
        elif req.get("op") == "read":
          await self.read(rid, req.get("path"), int(req.get("offset") or 0), req.get("length"))
        else:
          raise ValueError(f"unknown op {req.get('op')}")
      except Exception as e:
        if not self.channel.is_open():
          return
        self.send({"id": rid, "error": getattr(e, "strerror", None) or str(e)})
      finally:
        self.cancelled.discard(rid)
        self.reading = 0

  async def list(self, rid: int):
    part: list[dict] = []
    size = 0
    for route in await asyncio.to_thread(scan):
      for segment in route["segments"]:
        if not part or part[-1]["name"] != route["name"]:
          part.append({"name": route["name"], "segments": []})
        part[-1]["segments"].append(segment)
        size += 32 + 24 * len(segment["files"])
        if size > PART:
          self.send({"id": rid, "more": True, "routes": part})
          part, size = [], 0
    self.send({"id": rid, "routes": part})

  async def read(self, rid: int, path, offset: int, length):
    with open(resolve(path), "rb") as f:  # noqa: ASYNC230  # opening is quick; reads run off the loop, which may be sending video
      size = os.fstat(f.fileno()).st_size
      end = size if length is None else min(size, offset + int(length))
      if offset < 0 or end < offset:
        raise ValueError("bad range")
      self.reading, self.acked = rid, offset
      self.send({"id": rid, "size": size})
      f.seek(offset)
      while offset < end and rid not in self.cancelled:
        if offset - self.acked >= WINDOW:
          self.ack.clear()
          await self.ack.wait()
          continue
        chunk = await asyncio.to_thread(f.read, min(CHUNK, end - offset))
        if not chunk:
          break
        self.channel.send(struct.pack("<II", rid, offset) + chunk)
        offset += len(chunk)
    self.send({"id": rid, "done": True})
