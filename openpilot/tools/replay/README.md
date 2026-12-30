# Replay

`replay` allows you to simulate a driving session by replaying all messages logged during the use of openpilot. This provides a way to analyze and visualize system behavior as if it were live.

## Setup

To access routes from your comma account on the server, authenticate first using `auth.py`. Local replays with `--data_dir` read from disk and do not require authentication.

```bash
# Authenticate to access routes from your comma account:
python3 openpilot/tools/lib/auth.py
```

On a comma device, replay uses a private directory under `/data` for downloads and decompressed logs. It removes this directory on normal exit. Set `COMMA_CACHE` to a writable directory to reuse cached files across runs. With `--no-cache`, replay releases each temporary download after opening the video or reading the log.

## Replay a Remote Route
You can replay a route from your comma account by specifying the route name.

```bash
# Start a replay with a specific route:
openpilot/tools/replay/replay <route-name>

# Example:
openpilot/tools/replay/replay '5beb9b58bd12b691/0000010a--a51155e496'

# Replay the default demo route:
openpilot/tools/replay/replay --demo
```

## Replay a Local Route
To replay a route stored locally on your machine, specify the route name and provide the path to the directory where the route files are stored.

```bash
# Replay a local route
openpilot/tools/replay/replay <route-name> --data_dir="/path_to/route"

# Example:
# If you have a local route stored at /path_to_routes with segments like:
# 5beb9b58bd12b691/0000010a--a51155e496--0
# 5beb9b58bd12b691/0000010a--a51155e496--1
# You can replay it like this:
openpilot/tools/replay/replay "5beb9b58bd12b691/0000010a--a51155e496" --data_dir="/path_to_routes"
```

## Usage
For more information on available options, use the help command (`-x` / `--playback` is clamped to `0.2` to `8`):

``` bash
$ openpilot/tools/replay/replay -h
Usage: replay [options] [route]
Options:
  -a, --allow        Whitelist of services to send (comma-separated)
  -b, --block        Blacklist of services to send (comma-separated)
  -c, --cache        Cache <n> segments in memory. Default is 5
  -s, --start        Start from <seconds>
  -x, --playback     Playback <speed>
      --demo         Use a demo route instead of providing your own
      --auto         Auto load the route from the best available source (no video):
                     internal, openpilotci, comma_api, car_segments, testing_closet
  -d, --data_dir     Local directory with routes
  -p, --prefix       Set OPENPILOT_PREFIX
      --cabin        Load cabin camera (alias: --dcam)
      --wide-road    Load wide road camera (alias: --ecam)
      --no-loop      Stop at the end of the route
      --no-cache     Turn off local cache
      --qcam         Load qcamera
      --no-hw-decoder Disable HW video decoding
      --no-vipc      Do not output video
      --all          Output all messages including bookmarkButton, uiDebug, userBookmark
      --benchmark    Run in benchmark mode (process all events then exit with stats)
  -h, --help         Show this help message
```

## Visualize the Replay in the openpilot UI
To visualize the replay within the openpilot UI, run the following commands:

```bash
openpilot/tools/replay/replay <route-name>
cd openpilot/selfdrive/ui && ./ui.py
```

## Work with plotjuggler
If you want to use replay with plotjuggler, you can stream messages by running:

```bash
openpilot/tools/replay/replay <route-name>
openpilot/tools/plotjuggler/juggle.py --stream
```

## watch3

watch all three cameras simultaneously from your comma three routes with watch3

simply replay a route using the `--cabin` and `--wide-road` flags:

```bash
# start a replay
cd openpilot/tools/replay && ./replay --demo --cabin --wide-road

# then start watch3
cd openpilot/selfdrive/ui && ./watch3.py
```

![](https://i.imgur.com/IeaOdAb.png)

## Stream CAN messages to your device

On a DUT connected to a UP, `can_replay.py` has the UP replay a route's CAN messages as they were recorded, until the `up run` or `up ssh` that started it ends.
