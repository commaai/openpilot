# Cabana

Cabana is a tool developed to view raw CAN data. One use for this is creating and editing [CAN Dictionaries](http://socialledge.com/sjsu/index.php/DBC_Format) (DBC files), and the tool provides direct integration with [commaai/opendbc](https://github.com/commaai/opendbc) (a collection of DBC files), allowing you to load the DBC files direct from source, and save to your fork. In addition, you can load routes from [comma connect](https://connect.comma.ai).

## Log plots

Use **File → Log Plots** to open a layout in another Cabana window alongside the CAN editor.
The new window starts with the same replay selection, data directory and cursor time. It loads the
log independently so each window can be scrubbed separately. The plot workspace uses the
JotPluggler renderer, signal browser, CAN decoder, custom series editor, camera and map panes.

From the repository root, build with `scons openpilot/tools/cabana/cabana`. Try the following commands.

```bash
op juggle --demo --layout tuning
op cabana --plots --layout longitudinal '5beb9b58bd12b691/0000010a--a51155e496/1/q'
op cabana --plots --stream --buffer-seconds 45
op cabana --plots --layout gps_vs_llk --check-layout --data-dir /path/to/routes '<route>'
```

`op juggle` runs `cabana --plots`. The old `--install` command builds Cabana. A bundled XML
name such as `layouts/tuning.xml` selects its JSON equivalent. Arbitrary XML files are unsupported.
CAN decoding is automatic. Use `--dbc <name>` to override the detected database.
Use `--stream` for local cereal messages or add `--address <host>` for a device running the WebRTC bridge.
Use `--plots --help` for the complete option list.

`--check-layout` loads a layout without a display. With a route, it reports which curves have samples.
Missing fields can be expected on older logs. A malformed layout or a failed formula returns a nonzero exit code.
Bundled layouts and their local drafts can contain executable Python. Review code before placing it in
the layouts directory. Cabana rejects external JSON layouts with Python formulas.

## Usage Instructions

```bash
$ ./cabana -h
Usage: ./cabana [options] [route]

  route                     the drive to replay. find your drives at connect.comma.ai

Options:
  --help                    show this help
  --plots [options]         open log plots (use --plots --help for layouts and streaming)
  --demo                    use a demo route instead of providing your own
  --auto                    Auto load the route from the best available source (no video):
                            internal, openpilotci, comma_api, car_segments, testing_closet
  --qcam                    load qcamera
  --wide-road               load wide road camera (alias: --ecam)
  --cabin                   load cabin camera (alias: --dcam)
  --msgq                    read can messages from the msgq
  --panda                   read can messages from panda
  --panda-serial <serial>   read can messages from panda with given serial
  --socketcan <device>      read can messages from given SocketCAN device
  --remote <ip-address>     read can messages from a device at the specified ip-address
  --data_dir <dir>          local directory with routes
  --no-vipc                 do not output video
  --no-cache                turn off the local route file cache
  --dbc <file>              dbc file to open
```

## Examples

### Running Cabana in Demo Mode
To run Cabana using a built-in demo route, use the following command:

```shell
cabana --demo
```

### Loading a Specific Route

To load a specific route for replay, provide the route as an argument:

```shell
cabana "5beb9b58bd12b691/0000010a--a51155e496"
```

Replace "5beb9b58bd12b691/0000010a--a51155e496" with your desired route identifier.


### Running Cabana with multiple cameras
To run Cabana with multiple cameras, use the following command:

```shell
cabana "5beb9b58bd12b691/0000010a--a51155e496" --cabin --wide-road
```

### Streaming CAN Messages from a comma Device

[SSH into your device](https://github.com/commaai/openpilot/wiki/SSH) and start webrtcd with the following command:

```shell
cd /data/openpilot
./openpilot/system/webrtc/webrtcd.py --host 0.0.0.0 &
```

Then Run Cabana with the device's IP address:

```shell
cabana --remote <ipaddress>
```

Replace &lt;ipaddress&gt; with your comma device's IP address.

While streaming from the device, Cabana will log the CAN messages to a local directory. By default, this directory is ~/cabana_live_stream/. You can change the log directory in Cabana by navigating to menu -> tools -> settings.

After disconnecting from the device, you can replay the logged CAN messages from the stream selector dialog -> browse local route.

### Streaming CAN Messages from Panda

To read CAN messages from a connected Panda, use the following command:

```shell
cabana --panda
```

### Using the Stream Selector Dialog

If you run Cabana without any arguments, a stream selector dialog will pop up, allowing you to choose the stream.

```shell
cabana
```

## Additional Information

For more information, see the [openpilot wiki](https://github.com/commaai/openpilot/wiki/Cabana)
