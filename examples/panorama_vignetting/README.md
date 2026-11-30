# Panorama vignetting: a camera's vignetting from its own panorama frames

This example takes the RAW frames of a camera that only rotated (a sweep of a distant scene), registers them, fits the camera's
vignetting V from the frames alone — no flat field, no interpolation of the frames — and renders the panorama with and
without the correction. Two configs of record come with it:

| config | camera and lens | frames | V model |
|---|---|---|---|
| `config_fx3_14mm.toml` | Sony FX3, Sigma 14 mm (a Kannala–Brandt fit) | 11 indoor frames, two rows (pitch ≈ 0° and ≈ +14°), yaw over 360° | radial (see `summary.md` for the tensor comparison) |
| `config_fx3_8mm_rooftop.toml` | Sony FX3, 8 mm fisheye (a generic grid lens) | 10 rooftop frames, mostly yaw (−54° … +47°), pitch −5° … +27° | radial |

## Running it

```bash
export VGTK_DATA_ROOT=~/data/rc-panorama-2026            # the data root that holds the inputs (below)
julia --project=<env> examples/panorama_vignetting/run.jl examples/panorama_vignetting/config_fx3_14mm.toml
```

`<env>` is a Julia environment with PanoramaStitching, VisualGeometryToolkitCore, VisualGeometryToolkitEstimation,
VisualGeometryToolkitFeatures, VisualGeometryToolkitIO, VisualRadiometryToolkitCore, CUDA, CUDA_Runtime_jll, CUDNN_jll, LibRaw_jll, PNGFiles, JSON, SHA
and TOML; `Project.toml` in this folder is that environment (`julia --project=examples/panorama_vignetting -e 'using Pkg; Pkg.instantiate()'`).
It needs the VisualGeometryToolkit stack and VisualRadiometryToolkitCore (the vignetting models) as the folder's `Project.toml`
names them.

Every setting is in the config — nothing in `run.jl` has a default — and every input path is relative to `$VGTK_DATA_ROOT`.
The config's tables are named after what they configure (decision 11): `[registration]` the task verb's own settings,
`[rotation_problem.ransac]` and `[ransac]` the pairs' RANSAC, `[lag_overlap]` the lag pairs, `[rotation_averaging]` the averaging (its view-graph filters' tolerances still
`[registration]`'s), `[rotation_bundle_problem.levenberg_marquardt]` (and its `.stops`) the bundle,
`[registration] bundle` its refine by tag (`"track_check"` or `"levenberg_marquardt"`), `[vignetting_self_calibration]` (and its
`.stops`) the fit, its `solver` by tag (Core's `NormalCG` or `SparseCholesky`, the tag rule); `[vignetting]` the V model. A config states its
`config_version` (2); a config of an earlier layout (no `config_version`: version 1, every registration setting under
`[registration]`, the fit's under `[vignetting]`) is read through `run.jl`'s converter (`EXAMPLE_CONFIG_VERSIONS`,
VisualGeometryToolkitCore's `ConfigVersions`), so a stored config keeps loading.
Everything the run writes goes under VisualGeometryToolkitEval's results root (`$VGTK_RESULTS_ROOT`):
`<results>/panorama_vignetting/<name>/` holds the decode cache and the set's products: each step is a VisualGeometryToolkitEval
`Product` (DrWatson's `produce_or_load`: produced once, loaded after), in `<product>/<key>/` with its records (`_config.toml`,
`_provenance.toml`). The verified pairs are keyed by their settings, the registration by every `[registration]` setting and the
pairs' output (`REGISTRATION_TABLES`), the run's outputs (`run/<key>/`) by the whole config, `run.jl`'s content and the registration's output; every
key holds the code trees (PanoramaStitching's and the stack's). A produced product is reused: `run.jl <config> --force` (or
`run_example(config; force = true)`, which returns the run's directory) produces the run again. Products record the code they ran, so a run of record runs on committed code (`VGTK_SCRATCH=1` for scratch work). From a REPL,
`include("run.jl"); run_example("config_fx3_14mm.toml")` runs everything; each stage is a function and can be rerun alone.

The compute backend is the config's `[compute] device` (`"cuda"`). On a shared GPU without free memory, run once with
`PANORAMA_VIGNETTING_DEVICE=cpu`: the same kernels run on the host and give the same numbers to the solve's precision (the
atomic sums run in another order; the package's tests check log V device against host to 1e-6, the CG iteration count varies
by a few percent from run to run for the same reason); `run.log` and `summary.md` record which backend ran. A grid lens (the 8 mm rooftop) renders
on the device too (Core's Adapt rules carry its `SplineLens` into `image_warp`).

LoMa (the registration's descriptor and matcher) runs on ONNX Runtime's CUDA provider: the configs of record state
`[registration] execution_provider = "cuda"` (an error naming why where it cannot run; never the CPU). The CUDA 12 runtime
and cuDNN come from this environment's `CUDA_Runtime_jll` and `CUDNN_jll`, downloaded on first use, whatever runtime CUDA.jl
uses; `"auto"` runs there where a device is visible and on the CPU otherwise, with a warning naming why. ONNX Runtime uses
Julia's threads (`--threads`; in a Slurm job `--threads=$SLURM_CPUS_PER_TASK`). The provider is part of the cache keys of
the verified pairs and of the registration, both records hold LoMa's provenance, and `summary.md` states it.

## Inputs

Under `$VGTK_DATA_ROOT`:

- `panorama_good/14mm/*.ARW` and `vignetting/data/sony_fisheye/*.ARW` — the RAW frames, in capture order by name.
- `vignetting/data/ref_grid.json` — the 8 mm fisheye as a generic grid lens (`vgio/generic_camera/v2`).
- `panorama_good/derived/fx3-14mm-kb_fit.cameras-v4.json` — the 14 mm lens, a `vgio/cameras/v4` store. The config's
  `radial_center = "circle_center"` needs the camera's lens coverage (its image circle) in it; the copy migrated below holds
  none, so the run stops at the fit until the record with its coverage (RadiometricCamera's) is in its place. It is DERIVED: the
  original, `geometric_accuracy/results/logs/night_stars/fx3-14mm/kb_fit/lens.json`, is a `vgio/cameras/v3` file and is
  never modified. Produce the v4 copy once with VisualGeometryToolkitIO's `vgio_migrate`, which writes a new file, reads it
  back and compares it with the original number for number before it renames it into place:

  ```julia
  import VisualGeometryToolkitIO as VgtkIO
  root = ENV["VGTK_DATA_ROOT"]; mkpath(joinpath(root, "panorama_good/derived"))
  VgtkIO.vgio_migrate(joinpath(root, "geometric_accuracy/results/logs/night_stars/fx3-14mm/kb_fit/lens.json");
                      out = joinpath(root, "panorama_good/derived/fx3-14mm-kb_fit.cameras-v4.json"))
  ```

  (or the command line: `julia --project=<VisualGeometryToolkitIO> bin/vgio_migrate.jl file --out <new v4 path> --apply
  <original>`; without `--apply` it is a dry run).

## What each step does

1. **Decode** (`decoded_frames`). Each RAW file is read by VisualGeometryToolkitFeatures' `load_raw` (LibRaw through
   LibRaw_jll; the two steps `load_raw_mosaic` then `LinearRaw(mosaic; mode = :bin2, gain)`): 2 × 2 Bayer quads become one
   pixel of linear R, mean G and B (`1.0` = the white level), at half the sensor's resolution (the frames' map onto the
   camera's pixels is VisualGeometryToolkitCore's `raw_frame_map`, x ↦ 2x), each plane with its own map (`bayer_plane_map`: G at the quad
   centre, R and B ¼ px off) and a per-quad saturation mask (any of the four photosites at the white level). Each frame is decoded under
   its sensor model: `[decode] sensor_characterization` (required) names the body's vgio/sensor_characterization file under the data
   root — VisualGeometryToolkitCore's resolver `sensor_model` picks, per frame by its EXIF, the dark of its exposure (or the measured
   channel black) and the defects, which `load_raw` subtracts and joins to the mask — or states `"none"` (the file's black, no defects:
   the frames as before). The fit's panorama record and the summary state the record's SHA-256 (`sensor_characterization_sha256`), so
   a consumer comparing a camera calibrated under a record can check that the frames were decoded under the same one. With `[decode] cache = true`
   (opt-in; the configs of record set it) each RAW is decoded once and cached (below); with `false` every run decodes.
2. **Register** (`produce_pairs`, `registration`). `verify_pairs`: ASIFT detections (none within three scales of a saturated
   pixel: Features' detection mask; on the decoded frames' tone map, `detection_image = "tone"`, or on the RAW's
   variance-stabilized green, `"vst"`, decoded again under `[registration] sensor_characterization`: required, as `[decode]`'s, and
   with `"tone"` it must be `[decode]`'s record) described by DeDoDe and matched by LoMa,
   the rotation of every frame pair by RANSAC on bearings (Estimation's `Ransac` on a `RotationProblem`, the
   Student-t + uniform score at the outlier half-width `[rotation_problem.ransac] outlier_halfwidth_px`, Jeffreys and flat priors), produced as
   `verified_pairs/<key>/` before anything else runs on them, keyed by the matching and verification settings (every
   `[registration]` key but the near-duplicates' and the bundle's, the pairs' RANSAC tables, `[lag_overlap]` and, with
   `pairs = "lag_overlap"`, `[rotation_averaging]`), the inputs and the RAW files', the sensor records' and the lens's content: changing only the
   averaging or the bundle reuses the pairs, and a failure past them loses none of the hour they take. Then
   `register_rotations` on the pairs: robust rotation averaging over VisualGeometryToolkitEstimation's view graph, tracks
   (a near-duplicate pair, one whose frames share at least `near_duplicate_overlap = 0.90` of the smaller footprint by
   VisualGeometryToolkitCore's `view_overlap`, is averaged but seeds no track; `0` turns that check off), and the bundle of
   the rotations and track directions. `near_duplicate_deg` and `overlap_deg` (PanoramaStitching 0.7's optical-axis angles)
   are refused by name when a config is read. A grid lens is read
   as a `SplineLens` camera and projects through its forward spline, fitted over its imaged region. The rotations are
   kept in the registration's product (`registration/<key>/registration.jld2`), keyed by the registration settings, the inputs, the RAW files' and the lens's content and the verified pairs' output, with the bundle's
   termination record (its `FitResult`, through VisualGeometryToolkitIO's codec: a `ReturnCode` and a `StopRule`; a bundle given `max_iter = 0` runs no solve: no iteration, stop rule `IterationCap`) and its count of observations dropped at its start (a start prediction
   off the camera model's valid domain: such an observation is left out, the rest solved); `summary.md` states it.
3. **Fit the vignetting** (`VignettingSelfCalibration`, PanoramaStitching). Every pixel of every frame inside the domain (the camera's
   imaged region — the sensor ∩ its lens coverage ∩ its model's valid domain — less a rim margin at the coverage's edge; positive; its direction saturated in no frame, each frame's mask dilated by
   `[domain] saturation_margin_px` ≈ 3 × the bundle RMS) is
   one observation of
   `I_k(p) = L(R_k·f(p)) · V(u(p))`: the scene's radiance L in the pixel's direction times the vignetting V at its sensor
   point. The photo is read at its own pixel centres — no interpolation anywhere: the pixel's ray `f(p)` is the lens's
   back-projection, and the scene is a B-spline on the sphere (an azimuthal-equidistant chart, 1° controls, a Δ³ smoothness
   penalty) fitted together with V. log V is a cubic B-spline, RADIAL in the distance from a centre or a 2-D TENSOR spline
   over the sensor (VisualRadiometryToolkitCore's `LogVignetting`). The model is linear in log L, log V and the log gains: one
   linear least squares, each row the constraint of its observation — sensor point and log I — weighted by its whitening by
   its noise: the value's — each frame's own variance when its image carries one (a LinearRaw under a sensor model whose
   noise feeds it), else the read-noise fallback, weight I² (these configs: plain images, so the fits of 0.6 bit for bit) —
   and what `vignetting.observation_noise` adds: `"none"` or `"position"` (the sensor position too, the sensor point's σ the
   registration bundle's core scale, loss width over its efficiency constant, recorded in the registration record
   (`registration_<key>.jld2`); `observation_noise_iterations` its reweight-and-solve cycles after the first solve). Its normal equations are accumulated on the GPU, and it is
   solved by conjugate gradients there. V's scale is not observable (L can take any factor), so V is reported with mean
   log V = 0 over the domain — no special point is pinned.
   *The frames' exposure gains* (`vignetting.gain_correction`, required: `"none"`, `"intensity"` or `"channel"`): with
   `"intensity"` each frame has its own gain g_k, shared by every colour plane (`I_k = g_k·L·V`, g₁ = 1), with `"channel"` one per frame and colour plane
   (`g_kc`, g_1c = 1: a white balance that drifts too; V is one for all planes), divided out by the seam score and the
   corrected renders as well (per plane). Both configs fit them: the
   rooftop's daylight changed during the sweep (gains up to +18 %; without them V came out 7 % too dark at the domain's edge),
   and the 14 mm frames drift by up to 6.7 % (with the gains the seams' 1.4826·MAD fell from 0.107 to 0.102).
   *Why radial for the rooftop:* a sweep that turns mostly about the vertical cannot see a 2-D V's vertical tilt (a field
   that varies only with the ray's height is unchanged by a pure yaw, so L absorbs it). On the rooftop, a free 2-D V moved its
   maximum ~460 px off-centre. The tensor model needs frames with pitch and roll diversity; the 14 mm set has two rows, so
   its run also fits the tensor model — and it is not observed there either: its maximum lands 522 px off the principal
   point, it is 32 % asymmetric, and it leaves the seams worse than the radial V (config and `summary.md`).
   *The 14 mm image circle:* the sensor's corners lie outside this lens's image circle, so the frames go dark past
   ρ ≈ 1700 px. The circle was measured from the frames (where log G falls through the midpoint between its plateau and the
   corner floor) and is the camera's lens coverage, stored with the camera (a config's `[inputs] circle` is refused); a
   whole-sensor fit put V at 0.07–0.2 in the corners and amplified their noise. The 14 mm config's v4 store holds no coverage
   yet, so that config runs on the whole sensor until a derived v5 store with the measured circle replaces it.
4. **Score the seams** (`score_seams`, PanoramaStitching). At every pixel of an equirectangular raster seen by two or more
   frames: the median over the other frames of `log(I_k/V_k) − log(I_last/V_last)`, the frame shown last being the one the
   unblended render keeps. With the right V only noise, misregistration and parallax remain. Its rms and robust spread
   (1.4826·MAD) are reported for no correction and for the fitted V. **Saturated directions are excluded from every frame**
   (a clipped value is no observation, and the score reads the fit's own observations: a direction any frame sees saturated,
   its mask dilated by `[domain] saturation_margin_px`, is measured by no frame; PanoramaStitching 0.9, so the seam numbers
   differ from 0.8's). `seams_*.png` map it: red where the other frames are brighter than the shown one, blue darker (±0.3 in
   log), grey where fewer than two frames measure the pixel.
5. **Render** (`render_panorama`). Cylindrical, cylindrical equal-area and a rectilinear virtual camera, each corrected
   (divided by V) and uncorrected, unblended (the last frame that sees a pixel wins, so a wrong V shows as a step at every
   frame boundary), at ONE fixed exposure (1 / the 99.5 % green of the corrected cylindrical), LibRaw's daylight white
   balance (for viewing only) and sRGB-encoded (Features' `srgb_image`). The up frame is `level`: the vertical orthogonal to every frame's image x
   axis (a roll-free sweep), which holds whatever the frames' pitch.
   The renders show the REAL images: saturated pixels keep their clipped values (bright windows stay bright), the masks are
   only used by the fit and the seam score.

## The comparison of the fit's settings

`arms.toml` is the comparison of record of `VignettingSelfCalibration`'s settings: twelve arms, V `"free"` (self-calibration) or
`"fixed"` (held at the V of record, the `fixed_from` arm's fit, `selfcal_shared_gain_value`: one gain per frame and I²
weights) × the `gain_correction` (`"none"`, `"intensity"`, `"channel"`) × the `observation_noise` (`"none"`,
`"position"`), each on both sets (`config_fx3_14mm.toml`, `config_fx3_8mm_rooftop.toml`: their decode,
registration, domain, radial model and solver). An arm's name is its own label (`selfcal` or `given_v`; `no_gain`,
`shared_gain` or `plane_gain`; `value` or `value_point`), not its tags.

    julia --project=<env> examples/panorama_vignetting/compare_arms.jl examples/panorama_vignetting/arms.toml

Per set, a product keyed by `arms.toml`, the set's config and its registration's output writes
`<results>/panorama_vignetting/<name>/arms/<key>/results.json` and `results.md`: per arm the seams' 1.4826·MAD per colour plane and pooled over the
planes, their rms, the gains (`K × 3`), V's range, asymmetry and ring profile (100 px rings about the circle's centre), and
the warm fit time. A produced comparison is reused. The configs of record keep their settings until the table decides.

## Outputs (`<results>/panorama_vignetting/<name>/`)

| file | content |
|---|---|
| `decoded/linear_raws.jld2` | with `[decode] cache = true`: the decoded frames, VisualGeometryToolkitFeatures' decode cache (`load_raw(path; cache)`, a `FileCache`), one `LinearRaw` per RAW content, decode settings and noise (Features keys it by the noise's digest) — a derived cache, regenerable from the RAW files |
| `stages.log` | the last run's log of the decode and the stages (on disk as they run; copied into the run's `run.log`) |
| `verified_pairs/<key>/verified_pairs.jld2` | the verified pairs (the frames' detections and covariances; per pair its rotation, counts and inlier matches): an Eval `Product`, keyed by the matching and verification settings, LoMa's provider, the inputs, the decode settings, the content of the RAW files, of the decode's sensor record and of the lens, and the code trees |
| `registration/<key>/registration.jld2` | the registration (`d = R_k·f_k`, the first frame's camera frame), keyed the same way by every `[registration]` setting and by the verified pairs' output (their content hash: pairs produced again with other outputs are registered again) |
| `run/<key>/` | the run's outputs below, keyed by the whole config, `run.jl` and the registration's output, with the product's records (`_config.toml`, the config of record; `_provenance.toml`, the key, the driver, the inputs read, the outputs' content hash) |
| `panorama.json`, `panorama_map.json` (+ `.tiff`) | the results of record, a `vgio/panorama/v2.0` file (PanoramaStitching's `save_panorama`; read it with `load_panorama`): the camera, the frames' rotations camera → world (`d = R_k·f_k`, the world the first frame's camera frame, each frame's RAW file its image), the fitted V and the frames' gains (none with `gain_correction = "none"`) and the bundle's termination record (`fit`); V over the frame's pixels, a Float32 `vgio/raster` (`VgtkIO.load_raster`), a data result |
| `panorama_compare_<model>.json`, `panorama_compare_<model>_map.json` (+ `.tiff`) | the comparison fits (`compare_models`), the same record |
| `seams_uncorrected.png`, `seams_corrected.png` | the seam-ratio maps — display figures (8-bit PNG), not data |
| `cylindrical_*.png`, `equal_area_*.png`, `rectilinear_*.png` | the renders, `_corrected` and `_uncorrected` at the same exposure — display figures (sRGB PNG), not data: the results of record are `panorama.json` and its V raster |
| `summary.md`, `run.log` | the numbers: registration, the fits (retcode, residual spread, V's range, maximum and asymmetry), the seam spreads, the wall times |

**Viewing a run.** `compare_makie.jl` shows a run's uncorrected and corrected outputs in GLMakie (Features'
`compare_images`), one above the other with linked axes (pan and zoom move both), and a menu to switch between the projections and the seam maps:

```bash
julia --project=examples/panorama_vignetting examples/panorama_vignetting/compare_makie.jl $VGTK_RESULTS_ROOT/panorama_vignetting/fx3_14mm_indoor/run/<key>
```

From a REPL: `include("compare_makie.jl"); compare_makie("<results>/panorama_vignetting/fx3_14mm_indoor/run/<key>")`. `save_comparison(path, dir; view)` writes
the figure as a PNG.

**The decode cache.** The linear image is stored as the photosite code sums rather than 16-bit rounded linear values, so it
is lossless: the linear value is `(code/2 − black_p)/(white − black_p)·gain`, and reading the cache back gives load_raw's
values exactly (in the Float32 the pipeline uses). The mask is a separate file next to it; the render steps read only the
images, the fit and the seam score read image and mask. A rerun reuses the cache when a frame's RAW hash and the decode
settings (mode, gain, cache format) match `decode.json`; anything else decodes the frame again.

## Maintainers

The example's checks run in this environment, not in PanoramaStitching's test suite (they need VisualGeometryToolkitEval,
which the stack's allow-list keeps out of the package's tests): `run_checks.jl` is their entry point,

```bash
julia --project=examples/panorama_vignetting examples/panorama_vignetting/run_checks.jl
```

and `reproduce.toml`'s `checks` stage runs it. It runs `stage_cache_check.jl` (the verified pairs reused when only the
averaging or the bundle changes, recomputed when a pair setting, LoMa's provider or a RAW file changes; the registration
re-keyed when the pairs are produced again with other outputs) and
`autocalibration_check.jl` (the 14 mm bundle-equivalence check of the autocalibration, `RotationBundleProblem(tracks; fixed)`, against PanoramaStitching
7bbbea03's bundle on the same tracks; not run where its declared inputs are absent from the data root). Each exits 1 on a
failure. PanoramaStitching's own suite checks only that `run.jl` and the checks parse, and the example's retired keys.
