# JotPluggler

JotPluggler is openpilot's route and live-data plotting tool. It uses the
repository's ImGui/ImPlot UI stack.

## Import a PlotJuggler layout

JotPluggler can open an external PlotJuggler XML layout directly:

```bash
openpilot/tools/jotpluggler/jotpluggler \
  --layout /path/to/my-layout.xml \
  --demo
```

The importer preserves tabs, nested dock splits, plot titles, curve placement,
colors, saved ranges, Y limits, and the `Derivative` and `Scale/Offset`
transforms. It also translates the safe subset of PlotJuggler's Lua custom
math equations used by the bundled layouts. It never executes Lua from an XML
file; unsupported formulas and transforms are skipped with a warning so the
remaining plots can still be used.

Saving an imported layout writes JotPluggler JSON next to the source XML (for
example, `my-layout.json`) and leaves the original XML untouched. If that JSON
sidecar already exists, it is loaded instead of re-importing the XML.

The import regression tests compare all 14 bundled PlotJuggler layouts with
their JotPluggler equivalents, covering 89 plots and 212 curve placements.
