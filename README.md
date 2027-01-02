# PyStereo

Standalone AI stereo synthesis - convert 2D photos into side-by-side (SBS)
stereo pairs. Depth estimation, perspective warping, and inpainting run locally
via PyTorch (CPU / MPS / CUDA). Weights download on first use.

PyStereo is a standalone stereo synthesis service designed to be used on its own
or integrated into any application that needs 2D-to-SBS conversion over HTTP.

![The PyStereo web UI with a photo converted to a side-by-side stereo pair by SHARP Metal](docs/images/web-ui.jpg)

## Setup (macOS / Linux)

```bash
./bootstrap.sh
```

Manual equivalent:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

## Run

Download model weights before first use (~1-2 GB depending on depth model):

```bash
source .venv/bin/activate
python -m pystereo_core --download-model
# Free disk later:
# python -m pystereo_core --remove-model
```

### Web UI (browser)

Upload an image and watch each pipeline stage (depth, warp, inpaint) in the
browser:

```bash
source .venv/bin/activate
python app.py
```

Open **http://127.0.0.1:8766**

### Desktop GUI (`pystereo_core`)

PySide6 window with batch processing, model management, and an embedded server
toggle for HTTP service integration:

```bash
source .venv/bin/activate
python -m pystereo_core
```

### CLI batch mode

```bash
source .venv/bin/activate
python -m pystereo_core --cli --folder /path/to/photos --recursive
```

### HTTP service

The web UI and the desktop GUI both expose HTTP endpoints for integration:

- `GET /health` - returns `{"ok": true, "kind": "stereo"}`
- `POST /transform` - accepts a JPEG/PNG upload, returns an SBS JPEG, or
  the depth map alone with `output=depth`

The service is off by default: `/health` answers 503 and `/transform` 403
until it is enabled. Turn it on under "Integration service" in the web UI
(`service_enabled` in `settings.json`), with `PYSTEREO_SERVICE=1` for
headless runs, or with the desktop GUI's "Start server" button. The web UI
itself never uses these endpoints.

Optional `/transform` form fields: `method`, `depth_model`, `max_dim`
(processing resolution), `max_pixels`, `no_cache` and `depth_target`. Form
fields `/transform` does not know are ignored, not refused. `max_pixels` caps the
**output** SBS area in pixels - synthesis still runs at full resolution and
the result is downscaled just before encoding, so callers with a fixed
display budget (a headset, say) do not receive a 50 MP JPEG they will only
shrink. `no_cache=1` ignores SHARP predictions cached on disk and runs the
network again (for timing comparisons); loaded models stay resident.

`depth_target` sets the amount of depth in the pair: how far apart the
nearest subject and the far background end up, as a share of one eye's
width. With `0.015` and eyes 4000 px wide they sit 60 px apart in
disparity. It is the parallax stereo photographers measure: about `0.03`
looks natural (the "rule of 30"), `0.015` suits large screens such as TVs
and projectors, and up to `0.1` suits small screens such as phones. Valid
values run from `0.001` to `0.1`; anything else, or a value that does not
parse, answers 400. Without it each method keeps its own depth (SHARP's
fixed 63 mm baseline, the depth-map methods' divergence). It sets the
spread only, not where the scene sits relative to the frame: a caller that
places the pair itself still shifts it.

SHARP methods pick the camera baseline per photo: they measure the nearest
subject and the far background in SHARP's prediction (the 0.5th and 99.5th
percentile of the nearest depth in 8 px cells, so a stray splat does not
decide but a small object close to the camera still counts) and solve for
the baseline that gives the requested spread, with no upper limit, since
distant scenes such as aerial shots need a wide one. SHARP's depth scale is only a guess, but the target
is measured in pixels of the result, so that error cancels out. A photo
with no measurable depth range keeps the default baseline. The depth-map
methods measure their depth map the same way and scale their disparity so
that range spans the target; a nearly flat map (a span under 5% of the depth
range) is scaled as if it spanned 5%, so noise is not stretched into
depth. The log names the target, the measured depths, the
baseline and the resulting spread. The web UI and the desktop GUI always
use it for their own runs, from their shared "Depth" setting (3% unless
changed); only `/transform` without the field keeps each method's own
depth.

```bash
curl -F file=@photo.jpg -F depth_target=0.03 -o stereo.jpg http://127.0.0.1:8766/transform
```

The stereo pair's answer carries the header `X-Result-Cached`: `1` when the
SHARP prediction came from the disk cache, `0` otherwise (a new photo, the
cache off, or a method that does not use SHARP). A cached answer takes a few
seconds, a new photo many times that, so a caller that times its requests to
show an estimate can leave the cached ones out.

`output=depth` returns the depth map in place of the stereo pair: a
greyscale PNG, white nearest and black farthest. Nothing is warped or
inpainted, so it takes about as long as the depth model alone (a fraction
of a second once the model is loaded). It is always the Depth Anything
map, whatever stereo method is selected, and needs only that model
downloaded: `method` is ignored. `depth_model` picks the model, `max_dim`
bounds the image it is given and `max_pixels` the area of the map sent
back; with neither, the map has the photo's size. `depth_bits=16` returns
a 16-bit PNG, for callers that turn the depth into geometry and would
see 256 levels as steps on a smooth surface.

```bash
curl -F file=@photo.jpg -F output=depth -o depth.png http://127.0.0.1:8766/transform
```

### Caches

Two things grow on disk: SHARP predictions in `.sharp_cache/` (one `.npz`
per photo, 20-60 MB each) and web UI results in `outputs/`. The "Cache &
memory" panel in the web UI shows both sizes, clears either one, and sets
the limits (`sharp_cache_max_mb`, least recently used entries are evicted
after each prediction, default 2048; `outputs_keep`, latest N results,
default 10; 0 disables either). The same panel sets how long the resident
SHARP predictor survives idle (`sharp_idle_s`, default 0 keeps it loaded)
and can unload every model right away. The "Disable cache" checkbox next to
Generate skips reading `.sharp_cache/` for that run - the stages panel then
labels the prediction step "cache off" instead of "cached".

Any application can point its stereo service URL to `http://127.0.0.1:8766`
to use PyStereo for AI stereo generation.

Headless equivalent: `python app.py --host 127.0.0.1 --port 8766`

## Tests

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

Most of the suite runs in a few seconds and needs no model weights, no GPU
and no network: the models are replaced by stand-ins. It covers the HTTP
service (the on/off switch, request checks, settings, result files, the
depth output of `/transform`), the output pixel budget, settings from the
environment, the method registry, cache pruning, the checks that guard
deleting model files, and the warp on small synthetic arrays. Every pull
request runs this part on GitHub Actions, with a CPU-only PyTorch
(`requirements-ci.txt`).

The tests keep their settings, results, caches and logs in temporary
folders and never touch `settings.json`, `outputs/` or `.sharp_cache/`.

### Model tests

`tests/test_models.py` runs the real models through `/transform` on a small
made-up photo:

- a stereo pair from a depth-map method (`per_eye_inpaint`) and from SHARP
  (`sharp_alpha_full`),
- the depth map from each Depth Anything size (Small, Base, Large),
- SHARP's disk cache: the same photo a second time answers
  `X-Result-Cached: 1`.

They run with plain `python -m pytest` once the weights are downloaded, and
take about a minute, most of it loading SHARP. Download the weights in the
web UI (`python app.py`): the banner's **Download** for the stereo pack,
**Download** next to the depth model for Base and Large, and **Download
SHARP**. SHARP also needs the `ml-sharp` submodule (see Setup). A test whose
weights or packages are missing is skipped and says which; `-rs` lists the
reasons:

```bash
python -m pytest -rs               # everything; model tests skip without weights
python -m pytest -m "not model"    # only the quick tests
python -m pytest -m model -rs      # only the model tests
```

They check that each model runs and gives a sensible answer, not how good
it looks: a change to depth, warp or inpaint quality still has to be looked
at in the web UI.

## Standalone builds (PyInstaller)

With the repo venv active, install PyInstaller (`pip install pyinstaller`), then
from the repo root:

- **Batch tool:** `pyinstaller packaging/pystereo_batch.spec` -
  `dist/PyStereo/PyStereo.app` (large: PyTorch + Qt). Run
  `./dist/PyStereo/PyStereo.app` (add `--cli ...` for headless).
- **Web UI (Flask):** `pyinstaller packaging/pystereo_web.spec` -
  `dist/PyStereoWeb/PyStereoWeb.app`. Run `./dist/PyStereoWeb/PyStereoWeb.app`,
  then open **http://127.0.0.1:8766**.

Or use the convenience scripts:

```bash
# macOS
./compile-binaries-mac.sh

# Windows
compile-binaries-win.bat
```

Windows packages install Taichi the same way the macOS script already does.
Use Python 3.11 or 3.13 for that venv - Taichi has no 3.14 wheels, and a
3.14 freeze falls back to torch for `(taichi)` methods.

First launch still needs an explicit model download (web **Download**, batch
**Models** group, or `--download-model`) unless you ship weights separately.
Distribute either bundle by zipping the whole output folder, including
`_internal/`.

## Pipeline stages

1. **Depth estimation** - Depth Anything V2 (or configurable model)
2. **Foreground segmentation** - BiRefNet for depth healing
3. **Perspective warp** - sub-pixel forward splatting with z-buffer
4. **Inpainting** - LaMa (default) or AOTGAN for disocclusion fill
5. **SBS assembly** - left + right eye side-by-side JPEG output

## Stereo methods

Pick a method in the web UI, with `?method=name` on `/transform`, or
`--method name` on the CLI. The saved choice in `settings.json` is what
external HTTP callers get. Two families:

**Depth-map methods** run the pipeline above: monocular depth, BiRefNet
healing, forward warp, inpaint. Fast (a few seconds), commercial-safe
weights (Apache 2.0).

| Method | Label | Input | What it does |
|--------|-------|-------|--------------|
| `per_eye_inpaint` | Per-Eye Inpaint | depth map | Inverse cv2.remap warp with stretch-based occlusion detection. Each eye is inpainted independently - fast but fills may differ between eyes. |
| `fullres_warp` | Per-Eye Inpaint (Full-Res) (Deprecated) | depth map | Same warp strategy as Per-Eye Inpaint but at full source resolution. Downscales only for inpainting, then composites fills back via a feathered occlusion mask. Preserves maximum sharpness for the ~97% of pixels that are directly warped. |
| `bg_plate_fill` | Background Plate (Deprecated) | depth map | Hybrid z-buffer + cv2.remap warp with stereo-consistent background-plate fill. Inpaints foreground out of the source once, warps the clean plate into both eyes. Two-pass LaMa + Telea with colour correction and sharpening. |
| `routed_fill` | Width-Routed Fill (Deprecated) | depth map | Hybrid z-buffer warp with width-routed disocclusion fill. Narrow strips (≤ threshold) are mirror-filled from adjacent background pixels (CPU, zero dark bias). Wide regions use stereo-consistent bg-plate with anisotropic banded LaMa (independent horizontal crops limit FFC vertical context) + Poisson seam blending. Unilateral mask dilation toward foreground only. |
| `direct_fill` | Direct Anisotropic Fill (Deprecated) | depth map | Hybrid z-buffer warp with width-routed disocclusion fill. Narrow strips (≤ threshold) are mirror-filled from adjacent background pixels (CPU, zero dark bias). Wide regions are filled directly in each eye view via per-strip anisotropic crop inpainting (no background plate). Each strip gets a tight horizontal crop - LaMa sees only local texture. Poisson seam blending + unilateral mask dilation. |
| `clean_fill` | Clean Fill / AOT-GAN (Deprecated) | depth map | Hybrid z-buffer warp with per-eye AOT-GAN inpainting. AOT-GAN uses dilated convolutions (no FFC dark bias, no global texture cloning) so no width routing, banding, or bg-plate workarounds are needed. Unilateral mask dilation toward foreground only + Poisson seam blending. |
| `combo_fill` | Combo Fill / AOT-GAN (Deprecated) | depth map | Best of Methods 4 + 5: per-strip anisotropic crop inpainting with AOT-GAN. Narrow strips filled by CPU mirror (exact texture). Wide strips get tight per-component crops fed to AOT-GAN (no dark bias, no FFC global cloning, fast on small crops). Poisson seam blending + unilateral mask dilation. |
| `ldi_inpaint` | LDI Context-Aware Inpaint (Deprecated) | depth map | Context-aware layered depth inpainting (Shih et al., CVPR 2020). Uses three specialised partial-convolution networks to hallucinate depth edges, inpaint depth, and inpaint colour behind foreground objects. Produces a neural background plate that is warped into both eyes for stereo-consistent fill. |
| `iterative_fill` | Iterative Local Patch (Deprecated) | depth map | Per-eye disocclusion fill using depth-sorted iterative local patching. Breaks holes into connected components, sorts back-to-front by depth, and inpaints each patch locally with LaMa so each fill becomes context for the next. |

**SHARP methods** skip the depth map: Apple SHARP predicts a 3D Gaussian
splat of the photo (including a hallucinated layer behind occluders) and
both eyes are rendered from two virtual cameras 63 mm apart. The SHARP
weights are research-only (Apple ML Research license) - never bundled,
and the download shows the license. `sharp_metal` is the default method
wherever the ml-sharp code is there (the UIs, `/transform` without a
`method`, the CLI); builds without it, such as the packaged apps, default
to `per_eye_inpaint`. `sharp_detail` and later keep the
photo's own pixels wherever the original camera saw the surface, so only
the disocclusion band beside depth edges is generated.

| Method | Label | Input | What it does |
|--------|-------|-------|--------------|
| `sharp_depth` | SHARP Depth (Deprecated) | SHARP splat | Renders SHARP's 3D Gaussian scene to extract a high-quality metric depth map, then feeds it through the proven warp+inpaint pipeline (per_eye_inpaint). Better depth than Depth Anything, familiar warp look. Research-only license. |
| `sharp_mesh` | SHARP Mesh (Deprecated) | SHARP splat | Renders SHARP's depth as a forward-splatted mesh. Triangles fill small gaps naturally; large disocclusions get stretched from neighbours (no AI inpainting). Sharp edges at depth boundaries. Research-only license. |
| `sharp_splat` | SHARP Splat (Deprecated) | SHARP splat | 3D Gaussian splat via Apple SHARP, rendered from two virtual cameras 63 mm apart. True parallax for every object, no inpainting step. Slightly soft (SHARP works at 1536^2). Research-only license. |
| `sharp_metal` | SHARP Metal | SHARP splat | Pure splat render of SHARP's prediction by [metal-gauss](https://github.com/nandometzger/metal-gauss) (MIT), a standard 3D Gaussian splatting rasteriser in Metal kernels: every splat at its full size, sorted and alpha-blended. Cleaner edges and smoother surfaces than the other SHARP renderers, and the fastest render step. Apple Silicon only; needs `pip install 'metal-gauss>=0.4' ninja` and builds its kernels on first use. Falls back to the taichi renderer otherwise. Research-only license. |
| `sharp_taichi` | SHARP Taichi (Deprecated) | SHARP splat | Same EWA Gaussian splatting as sharp_splat but compositing runs on Metal/GPU via taichi (5-10x faster). Falls back to the torch renderer if taichi is not installed. Research-only license. |
| `sharp_splat_full` | SHARP Splat (full taichi) (Deprecated) | SHARP splat | Same z-buffer EWA look as sharp_splat, but the entire render path - projection and compositing - runs as Taichi kernels, no torch in the renderer. Both eyes render in about a second. Falls back to torch when taichi is unavailable. Research-only license. |
| `sharp_alpha_full` | SHARP Alpha (full taichi) | SHARP splat | Depth-sorted alpha compositing (the SHARP Alpha look) at standard 1536 resolution, pure splat colour, with the whole render path in Taichi. Fastest render step of the SHARP methods. Falls back to torch when taichi is unavailable. Research-only license. |
| `sharp_detail` | SHARP Detail (Deprecated) | SHARP splat | Same SHARP splat geometry as sharp_splat, but colour is re-sampled from the original photo wherever the original camera could see that surface (most pixels; splat colour only in the disoccluded band). Full photo sharpness, same 3D geometry. Research-only license. |
| `sharp_hires` | SHARP Hi-res Detail (Deprecated) | SHARP splat | sharp_detail with SHARP run at 2688^2 instead of 1536^2 (1344^2 Gaussian grid, 3.6 M Gaussians): tighter silhouettes and a visibly sharper disocclusion band. ~5x slower prediction (about 95 s on an M-series Mac), 3x memory. Experimental - outside the model's training resolution. Research-only license. |
| `sharp_alpha` | SHARP Alpha (Deprecated) | SHARP splat | sharp_hires rendered with proper 3DGS compositing: Gaussians depth-sorted per pixel and alpha-blended front to back, median depth. Cleanest silhouettes and sharpest disocclusion band of the SHARP methods. Slow: about 2 min per photo on an M-series Mac (the per-pixel sort runs in torch). Research-only license. |
| `sharp_alpha_taichi` | SHARP Alpha (taichi) (Deprecated) | SHARP splat | Same output as sharp_alpha, rendered by a taichi tile rasteriser on Metal/GPU: the render step drops from about 2 min to under a second, leaving SHARP prediction (~90 s at 2688^2) as the only cost. Needs taichi (pip install taichi, Python <= 3.13); falls back to the torch renderer otherwise. Research-only license. |

On Apple Silicon with metal-gauss installed, `sharp_metal` gives the
cleanest picture at SHARP's stock size: the other renderers either keep
only the front surface per pixel (the z-buffer methods) or cap each
splat at 7 px on screen (the taichi and torch alpha renderers), while
metal-gauss draws every splat in full. metal-gauss 0.2 crashes with
current PyTorch; use 0.4 or later.

Elsewhere, `sharp_alpha_full` is the choice: the same SHARP prediction,
blended by Taichi with each splat capped at 7 px. On one 2048x1536
photo on an M4 with 32 GB, both take about 14 s per new photo (11 s of
it SHARP's prediction) and peak at about 17 GB.

The other SHARP methods are deprecated. Five keep only the front splat
per pixel (`sharp_splat`, `sharp_taichi`, `sharp_splat_full`,
`sharp_detail`, `sharp_hires`), which makes faces soft and outlines look
cut out. `sharp_depth` warps and fills from SHARP's depth, which leaves
the background misaligned behind people. `sharp_alpha_taichi` runs SHARP
at 2688^2, about 90 s and 36 GB per photo, for no better picture, and
`sharp_alpha` is the same with a renderer about 17x slower.

Taichi 1.7 has wheels for Python 3.9-3.13 only; on a 3.14 venv the
taichi methods use the torch renderer instead - the result line in the web UI shows which renderer
actually ran. The SHARP predictor stays loaded between photos (about
8 s saved per photo after the first) and unloads after 60 s idle.

The prototypes these came from, with side-by-side outputs, are in
`../stereo-experiments/README.md` (exps 13-21).
