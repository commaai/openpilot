# Live

Plot, CAN, logs, inspector and video follow a live edge. A route opened live is a store whose last slot grows.

| URL | Source | Signaling | Data |
|---|---|---|---|
| `/<dongle>/live` | the device's webrtcd | athena startStream | camera tracks + cereal services |
| `/live/local` | a webrtcd on this PC (openpilot, sim, tools/replay) | the daemon forwards the offer to 127.0.0.1:5001 | same |
| `/live/panda` | WebUSB to a panda, receive only: never sends CAN or changes the safety mode | none | CAN, panda health |
| `/live/replay` | a route's rlog played back as if live | none | cereal services |
| any route | the device first: while it's online, its segments' files over WebRTC (the "p2p" source, first in data/sources.js), and what comma's servers derive from qlogs (thumbnails, events, GPS) is derived from its qlogs; the API's files for what it doesn't have, or when it stops answering | athena startStream | rlog, qlog, cameras, clips, device state |

## Device protocol

The offer's request gains optional fields; a device without them answers as stock webrtcd does (JSON carState and
deviceState on "data"):

```
startStream(sdp, enabled, services?: [name], cameras?: [road|wideRoad|driver], files?: bool)
data channel "data"    unchanged: JSON {type, logMonoTime, valid, data}, and the existing ping/pong/disconnect
data channel "cereal"  binary, device → browser: one capnp Event per message, exactly as logged, for `services`
data channel "files"   request/response, read-only, confined to the log root; requests go at once, answered in order:
  → {id, op: "list"}                    ← {id, routes: [{name, segments: [{n, t (mtime), files: {name: size}}]}]}, in parts
  → {id, op: "read", path: "<route>--<n>/<file>" | "clips/<file>", offset?, length?}
  ← {id, size} then binary chunks (8-byte id + offset header, ≤64 KB), ← {id, done} | {id, error}
  → {id, op: "ack", offset} as chunks arrive: the device sends at most 2 MB past the last ack; cancel: → {id, op: "cancel"}
```
Sessions without cameras (files, services) don't end each other or a stream, and webrtcd runs whenever the device is
offroad, so reading files neither waits on nor starts the cameras.
