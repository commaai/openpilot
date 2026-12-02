# Live

Plot, CAN, logs, inspector and video follow a live edge. A route opened live is a store whose last slot grows.

| URL | Source | Signaling | Data |
|---|---|---|---|
| `/<dongle>/live` | the device's webrtcd | athena startStream | camera tracks + cereal services |
| `/live/local` | a webrtcd on this PC (openpilot, sim, tools/replay) | the daemon forwards the offer to 127.0.0.1:5001 | same |
| `/live/panda` | WebUSB to a panda, receive only: never sends CAN or changes the safety mode | none | CAN, panda health |
| `/live/replay` | a route's rlog played back as if live | none | cereal services |
| any route | the device first: while it's online, its segments' files over WebRTC (the "p2p" source, first in data/sources.js), and what comma's servers derive from qlogs (thumbnails, events, GPS) is derived from its qlogs; the API's files for what it doesn't have, or when it stops answering | athena startStream | rlog, qlog, cameras, clips, device state |

## Sources, in order

What a page shows comes from backends tried in an order, through `data/query.js`: the device peer to peer first, then
comma's servers (the API, or athena for the device's state and clips). A backend that fails is held down for a while
(`data/health.js`) and skipped with its reason, so the next ask goes straight to the next one. Each answer says which
backend gave it and what each one before it did. The status panel's Sources section lists both, and the device page's
chip shows whether its data comes from the device. Peer to peer needs openpilot 0.11.4 or newer (`P2P_VERSION` in
p2p.js), whose webrtcd has the channels below. Older devices go straight to the API.

| What | Order | How |
|---|---|---|
| drives (device page) | API, else the device's own list | the device's segments laid over the API's, and drives only it has added, within 5 s |
| route record | API, device, daemon / commaCarSegments | the device's segments laid over the API's record |
| log and camera files | device, daemon, API, … (`AUTO`) | a device on a metered connection is asked for its camera files last |
| car battery | device, athena | athena is started too if the device hasn't answered within 2.5 s |
| clips | device, athena | strictly one after the other |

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
