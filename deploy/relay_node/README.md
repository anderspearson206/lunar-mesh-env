# Cube-rover relay node (dry run)

Decides where the cube rover should sit so the scripted rovers (mushrs) stay connected to the base
station. **It only logs a recommended target. It contains no motor or actuation code.**

## Files to copy to the rover (scp)
- `relay_core.py`, `run_node.py`  (numpy + scipy only; the rover's `~/venv` has both)
- `relay_tables_gasworks.npz`     (5.6 MB, precomputed from the radio map, see below)

```
scp deploy/relay_node/{relay_core.py,run_node.py,relay_tables_gasworks.npz} astrobotic@<rover>:~/relay_node/
```

## Run (on the rover)
```
~/venv/bin/python run_node.py --source serial:/dev/ttyUSB1@115200 --esp32 --period 20 --log relay_dry_run.jsonl
```
Other sources: `stdin`, a file of JSON lines, `udp:<port>`. See the module docstring of `run_node.py`
for the message formats. Output is one JSON line per `--period` with `"dry_run": true`.

## Rebuilding the tables (workstation, needs the radio-map cache)
```
python examples/build_relay_tables.py --scenario conf/scenarios/gasworks_relay.yaml
```
Tables depend on the scenario's base-station position, routes, and threshold; rebuild if any change.

## Checks that exist
- `tests/test_relay_core.py`: route tracking, relay choice, RSSI bias correction, node I/O.
- `examples/relay_core_replay.py`: closed-loop in the simulator against the `relay` benchmark arm; with
  `--world-offset-db` it tests the RSSI correction against a world that differs from the map.

## ASSUMED / NOT YET KNOWN (must be settled before any real use)
- **Grid origin.** `--origin-grid` defaults to 128,128 (ENU origin at the grid centre). The real lat/lon of
  the grid origin is not known yet; positions are wrong until it is set.
- **ESP32 serial format** in `parse_esp32` is a guess ({"from","x","y","rssi"}); confirm against real output.
- **Radio band and rates.** Maps are 5.8 GHz predictions; the ESP32 mesh is likely 2.4 GHz and much slower.
  The constant dB bias estimate absorbs a fixed hardware offset but not a different propagation pattern.
- **Heading** of the rover is unsolved on the rover; this node outputs a target, bearing and distance only.
- **Mushr speed** (0.2 m/s) and the 20 s planning step are the simulator's values.
- Loop routes only are fully supported (ping-pong is approximate near turn-arounds).

## Before the rover ever moves on this output
The rover has no e-stop in software, no geofence and no command watchdog. Add those first, run dry
(log only) outdoors, compare the logged targets with what you expect, and have a person at the e-stop.
