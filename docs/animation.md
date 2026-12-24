# Photoreal animation

`prisma animate` renders a numbered PNG sequence. Put `motion` tracks in your
scene to move parts or their parents. Use an optional camera path to move the
view. The worker traces each shutter slice with the whole scene at that pose,
so moving objects affect shadows and reflections as well as silhouettes.

## Run it

From the repository root, with a C++20 compiler and Python 3:

```sh
make build/studio
shot=$(mktemp -d)
cat > "$shot/scene.json" <<'JSON'
{
  "version": 1,
  "camera": {"eye":[0,140,480], "target":[0,60,0], "fov":36},
  "materials": {"orange":{"color":[0.8,0.13,0.025], "metal":0, "rough":0.35}},
  "parts": {
    "block": {
      "shape":"box", "size":[30,60,30], "material":"orange",
      "motion":[
        {"time":0, "pos":[-90,30,0], "rot":[0,0,0]},
        {"time":1, "pos":[90,30,0], "rot":[0,90,0]}
      ]
    }
  }
}
JSON
printf '{}\n' > "$shot/photo.json"
./prisma animate "$shot/scene.json" --photo "$shot/photo.json" \
  --out "$shot/frames" --start 0 --end 1 --fps 12 --width 128 --spp 32 \
  --shutter 0.5 --slices 8 --workers 4
printf 'Frames: %s/frames\n' "$shot"
```

The first frame is `frame-0000.png`. Frame centers are `start + index / fps`,
up to but not including `end`. Use a new or empty output directory. Frames are
saved one at a time and are never replaced. If a job fails, already saved
frames remain. Look for an `event: "frame"` JSON record per saved frame and a
final `event: "animation"` summary with update, render and total times in ms.

`--shutter` is the fraction of a frame interval that the shutter is open. Its
default, `0.5`, means 180 degrees. `--slices` (default `8`) samples the midpoints
of equal intervals across the centered shutter window. Times before zero hold
the initial pose. `--slices 1` samples the center only, and `--shutter 0` puts
all slices at the center. `--spp` is the **total** per pixel, at most 256, and
must be divisible by the slice count. Raise the slice count if fast motion
looks stepped. The denoiser runs once using guides from the last slice; it can
affect blur edges. Static results can differ at rounding boundaries because
multiple slices add the same samples in a different floating-point order.

Use `--camera path.json` with a JSON list of keyframes such as:

```json
[
  {"time":0, "eye":[0,140,480], "target":[0,60,0], "fov":36},
  {"time":1, "eye":[65,150,455], "target":[0,60,0], "fov":42}
]
```

Times must increase. Eye, target and field of view use time-aware Catmull-Rom
interpolation and hold the first or last pose outside the path. A Photoreal
`focal_mm` setting still overrides field of view. With `--vapor`, omit `seconds`
from the vapor settings to use the time of each slice.

In `prisma live`, send an `animate` action with the same fields, but pass
`photo` as an inline object and `camera` as an inline list. Read all progress
lines until the animation summary or an `ok: false` error. The session returns
to its prior time afterward.

```jsonl
{"animate":{"out":"out/live-frames","photo":{},"start":0,"end":1,"fps":12,"width":128,"spp":32,"shutter":0.5,"slices":8,"workers":4}}
```
