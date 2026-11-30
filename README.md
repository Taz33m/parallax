# Parallax

**Temporal neural reconstruction in WebGPU.** Parallax reconstructs a full-resolution frame from a jittered, quarter-resolution raster and the previous frame’s history. A 687,700-parameter FP16 U-Net predicts filter coefficients for each 16×16 output tile.

**[Download the workbench](https://github.com/Taz33m/parallax/raw/refs/heads/main/parallax.html)** · **[Watch the 15-second walkthrough](https://raw.githubusercontent.com/Taz33m/parallax/main/media/parallax-study.mp4)** · [Reproduce the study](#training-and-reproduction)

[![Parallax workbench showing the same Meridian Court frame reconstructed with fixed temporal coefficients on the left and a temporal U-Net on the right](media/workbench.webp)](https://raw.githubusercontent.com/Taz33m/parallax/main/media/parallax-study.mp4)

| U-Net reconstruction pass | Complete frame | Temporal stability |
| :--- | :--- | :--- |
| **0.46 ms** median · **0.72 ms** p99 | **1.40 ms** p99 | **5.24×** lower instability than bilinear |
| 1080p orbit · Apple M5 Pro | 2,000 measured frames · headless Chrome | 96 scored frames · held-out Meridian Court |

Open the downloaded HTML in Chrome with a WebGPU adapter that supports `shader-f16`. The file includes the trained model and runs offline. The viewer opens on held-out fast-pan frame 20. Drag the divider to compare fixed coefficients on the left with the U-Net on the right. Press Play to inspect motion, or switch to the error heatmap to compare both outputs against the native reference.

[Quality results](#held-out-reconstruction-quality) · [Timing and memory](#m5-pro-frame-time-and-memory) · [Design lineage](#design-lineage) · [Limitations](#limitations)

## Held-out reconstruction quality

Meridian Court was excluded from training. The table covers 96 consecutive-frame outputs at 1920 × 1080, with 32 scored frames for each of three camera paths. Both neural methods use readbacks from the actual browser shaders. Every method receives the same noisy 960 × 540 samples and the same jitter offsets.

| Reconstruction | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Static instability ↓ | Depth-rejected L1 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bilinear | 26.41 | 0.6446 | 0.3173 | 0.05155 | 0.06949 |
| Lanczos-3 | 24.65 | 0.5657 | 0.3399 | 0.06794 | 0.07916 |
| Spatial U-Net | 27.71 | 0.7475 | 0.2749 | 0.03821 | 0.06471 |
| Fixed temporal | 29.89 | 0.8762 | 0.1986 | 0.00905 | 0.06516 |
| Temporal U-Net | 29.87 | 0.8691 | 0.1965 | 0.00983 | 0.06623 |

The independently trained spatial model has the same architecture, motion inputs, optimizer schedule and loss. Its history inputs and blend weight are disabled. Restoring the history pathway reduced instability by **3.88×** relative to this ablation. Lanczos-3 sharpened the injected noise as well as scene edges.

**How the scores were computed.** PSNR uses unit-range RGB. SSIM uses an 11 × 11 Gaussian window with σ = 1.5. LPIPS uses the calibrated SqueezeNet v0.1 model on the full native image. These three columns average frame scores equally. Eight warm-up frames precede each scored sequence. The pretrained LPIPS network is used only for evaluation. [LPIPS implementation](https://github.com/richzhang/PerceptualSimilarity)

**What counts as static.** Instability is the mean absolute RGB change at the same screen pixel in consecutive outputs. The common mask requires a visible foreground surface, matching reprojected depth, motion below approximately 0.52 output pixels, and a native-reference change of at most two 8-bit levels in every channel. The flow cutoff accounts for quantization in the diagnostic buffer. The reduction uses 69,633,969 eligible pixel pairs across 93 within-clip transitions. Sky is excluded from this metric. Full-image quality scores include it. [Per-path results and pixel counts](results/quality.json) · [Per-frame measurements](results/per-frame-quality.json)

## What do the learned coefficients buy?

On Meridian Court, four global coefficients produced **8.0% lower static-region instability** than the U-Net. The U-Net had a small LPIPS advantage (0.19653 versus 0.19862). On the fast-pan clip alone, mean absolute RGB error on depth-rejected foreground pixels was 0.05148 for fixed coefficients and 0.05243 for learned coefficients. This mask identifies failed depth consistency and includes newly exposed surfaces and silhouette mismatches. [Per-path results](results/quality.json)

Both filters used the same raster input, jitter correction, reprojection, depth test, neighborhood statistics and blend equation, with independent histories. The fixed variant fits one global vector for smoothing, detail, history weight and variance radius. Its four exported FP16 logits are `[4.2578125, 0.147705078125, 1.03515625, -0.162841796875]`. It uses the same training scenes, four-frame clips, seed, objective and 240 AdamW updates, with a 75× larger learning rate for the four directly optimized scalars. No holdout frames entered the fit. [Fixed model](models/fixed.json) · [Shared resolve](web/shaders/reconstruction.wgsl)

| 1080p fast pan · M5 Pro | Dispatches | Compute p50 / p99 (ms) | Frame completion p50 / p99 (ms) |
| --- | ---: | ---: | ---: |
| Fixed temporal | 1 | **0.33 / 1.11** | **0.80 / 1.70** |
| Temporal U-Net | 12 | 0.92 / 2.10 | 1.50 / 2.80 |

The fixed filter saved **0.59 ms of median GPU compute** in this run. Each filter ran alone for 90 warm-up frames and 2,000 timed frames, on the same seed-151 pan trajectory, fixed first and U-Net second. Timings include browser timestamp quantization and run-to-run hardware variation. The interactive split viewer runs both histories. [Timing protocol and results](results/coefficient-timing.json) · [4,000 raw timings](results/coefficient-times.csv.gz)

### Where the U-Net wins on the fast pan

The U-Net reduced **spatial LPIPS in 9 of 12 motion and visibility groups**. Its largest margin was on foreground moving under 2 pixels/frame that failed the in-view depth test (0.23834 versus 0.24695). Fixed coefficients had lower RGB L1 in that same group (0.08431 versus 0.08539). The U-Net’s sole group-average RGB win came on **accepted history under 2 pixels/frame** (0.018580 versus 0.018594, a 0.07% reduction, with lower error on 27 of 32 frames).

| Foreground motion (output px/frame) | Accepted history | Rejected in view | Entered view |
| --- | ---: | ---: | ---: |
| <2 | +0.000013 / +0.00571 | −0.001081 / +0.00861 | −0.000839 / +0.00626 |
| 2–<8 | −0.000135 / +0.00273 | −0.001258 / +0.00653 | −0.000467 / +0.00093 |
| 8–<24 | −0.000308 / +0.00028 | −0.001257 / +0.00319 | −0.000296 / −0.00087 |
| ≥24 | −0.000156 / −0.00088 | −0.001103 / +0.00116 | −0.000115 / −0.00064 |

Each cell gives **RGB L1 gain / spatial LPIPS gain**, computed as fixed minus U-Net. Positive values favor the U-Net. The 12 groups partition 48,133,488 foreground pixel observations from frames 8–39 of the seed-151 pan. Motion comes from current depth and the captured camera matrices. The shader supplies the shared history-validity bit. In-view rejection is a proxy for disocclusion that also includes silhouette and depth-sampling mismatches. Entered-view pixels reproject beyond the previous viewport. Spatial LPIPS uses the full-frame SqueezeNet v0.1 distance map, then averages it within each mask. Receptive fields include neighboring pixels. [Counts, absolute scores and frame wins](results/fast-pan.json) · [Analysis and crop selection](study/fast_pan.py)

Open **Fast pan** in the viewer to inspect five matched 96 × 96 crops. In frame 12, diagonal bands show the largest local spatial LPIPS gain on the sampled grid (0.32982 fixed, 0.28485 U-Net). In frame 26, the U-Net wins the whole silhouette crop, while fixed wins on its depth-rejected pixels. Frame 17 shows the strongest fixed-filter RGB win. Each example includes the native reference, both outputs, a signed RGB-error map and a button to locate it in the live frame. These examples were selected by score across all 32 frames. [Download the viewer](https://github.com/Taz33m/parallax/raw/refs/heads/main/parallax.html)

## M5 Pro frame time and memory

Apple M5 Pro, 20 GPU cores, 48 GB unified memory, macOS 27.0, headless Google Chrome 158.0.8127.37. Each row contains **2,000 measured frames** following 90 warm-up frames on a continuous orbit. The run used the hardware Metal adapter and Chrome's default WebGPU settings.

| Output | Frame completion p50 / p99 (ms) | GPU frame p50 / p99 (ms) | Reconstruction p50 / p99 (ms) | Logical GPU MiB | Resident Δ MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1280 × 720 | 0.70 / 1.30 | 0.46 / 0.98 | 0.39 / 0.66 | 36.9 | 30.2 |
| **1920 × 1080** | **0.90 / 1.40** | **0.59 / 0.98** | **0.46 / 0.72** | **75.6** | **112.8** |
| 2560 × 1440 | 1.20 / 1.60 | 0.92 / 1.25 | 0.66 / 0.92 | 129.8 | 187.5 |

- **Frame completion** starts immediately before JS encodes the frame and ends when the submitted GPU work completes. One frame is in flight. The timed work includes the native reference render, low-resolution render, all inference dispatches and the comparison composite. Display refresh, compositor presentation latency, compilation and query readback are outside the interval.
- **GPU frame and reconstruction** use pass timestamps. Browser timestamp quantization is visible in the raw samples. Each percentile uses the nearest-rank statistic. [Hardware and timing summary](results/performance.json) · [All 6,000 timing samples, gzipped CSV](results/frame-times.csv.gz)
- **Pass count** is four per steady-state frame with either filter running alone. The split viewer adds a second compute pass for the fixed filter. The two raster passes feed one compute pass, followed by one presentation pass. A fifth pass builds the directional shadow map once per camera and light setup. The reconstruction pass contains 12 ordered dispatches, covering input packing, ten convolutions and a full-resolution resolve. [Compute pass implementation](web/network.js) · [WebGPU dispatch usage scopes](https://www.w3.org/TR/webgpu/#programming-model)
- **Memory** is shared with the CPU on this Mac. The logical budget counts model weights, activations, uniforms, geometry, color and depth textures, ping-pong history, debug output, and one canvas image. It budgets depth24plus at four bytes per pixel. Resident Δ is a separate OS observation from a fresh Chrome GPU process per resolution. It uses the median of three post-warm-up snapshots minus the pre-scene baseline for resident graphics and IOSurface mappings. Browser caches and presentation surfaces can change this value. [Raw memory snapshots](results/memory.json) · [Sampling code](study/memory.py)

## Run the workbench

For development, serve the repository root over localhost or HTTPS. The browser needs WebGPU and `shader-f16`. All trained parameters are included. The demo runs without a build, package install or inference framework.

```sh
python3 -m http.server 8421 --bind 127.0.0.1
```

Open [the local workbench](http://127.0.0.1:8421/). It starts paused on frame 20 of the measured fast-pan clip. Drag the divider or focus it and use the arrow keys. Both halves show the same instant. The Left comparison selector also offers the original bilinear view. **Error heatmap** displays mean absolute RGB error against the clean native render, with unit-range error multiplied by 12. **Ghost rejection** marks depth-rejected pixels in red and depth-valid pixels whose history was color-clamped in cyan. Change the camera path to play a slow orbit or fast pan. Changing the path or resolution resets history.

The inspector’s compute trace plots the peak GPU reconstruction time in each group of 25 recorded frames from the 1080p M5 Pro benchmark. The Measurements view compares instability across all five methods.

## Design lineage

The history-rejection design follows SVGF's geometric rejection (backprojected depth, normals, mesh ID) and adds a variance-clamped color clamp from the TAA lineage. SVGF is analytic — a fixed edge-avoiding à-trous kernel with luminance-variance weighting — and its authors name highly aliased primary rays as a failure case, which is precisely this task's degradation. This work keeps the geometric rejection, replaces the fixed kernel with learned 16×16 coefficient prediction, and measures the difference.

Parallax implements the depth-consistency test. Normals and mesh IDs belong to the original SVGF consistency test. The held-out experiment compares Parallax with bilinear, Lanczos-3, an independently trained spatial U-Net, and the fitted fixed-coefficient temporal resolve. The spatial comparison measures the contribution of history within this architecture. [Schied et al., HPG 2017](https://research.nvidia.com/labs/rtr/publication/schied2017spatiotemporal/) · [Parallax rejection shader](web/shaders/reconstruction.wgsl)

## How reconstruction works

1. **Capture a paired observation.** The rasterizer draws a clean native reference and a second image at half width and half height. A repeating 16-phase Halton offset moves the low-resolution projection. Each shaded surface pixel receives a synthetic noise estimate built from a varying budget of one to four draws. The G-buffer stores noisy RGB and linear eye depth together. The reference is used for supervision and inspection.
2. **Undo jitter and find the previous surface.** For output pixel center `p + 0.5`, the low-resolution sample position in texel-edge coordinates is `(p + 0.5) / 2 + jitter`. The shader samples color there and takes point depth from the corresponding texel. The unjittered current ray and that depth define a homogeneous clip position. Multiplying by `previousVP × inverse(currentVP)` gives the previous screen coordinate and expected previous eye depth. The backward motion vector is `previousUV − currentUV`. The sky uses a direction at infinity.
3. **Reject incompatible depth.** History must be on screen, in front of the previous camera, and within `0.035 + 0.012 × expectedDepth` of the stored previous eye depth. Sky must reproject onto sky. Missing history resets to the current spatial estimate.
4. **Predict local filter coefficients.** The 687,700-parameter U-Net takes RGB, depth, two motion components, validity, two jitter components and reprojected RGB. It samples these features at the center of each 16 × 16 output tile. Four stride-two 3 × 3 convolutions use 16, 32, 64 and 128 channels. The bottleneck goes from 128 to 192 and back. Four nearest-upsample decoder stages concatenate encoder skips and produce 64, 32, 16 and 4 channels. Weights, activations and convolution accumulation use FP16.
5. **Resolve every output pixel.** The shader interpolates four predicted coefficients across tiles. They control spatial smoothing, detail enhancement, history weight and the variance radius. A depth-valid history sample is clamped to the intersection of the current 3 × 3 RGB extrema and a channelwise mean ± learned multiple of standard deviation. The blend uses the current spatial estimate and this clamped sample. Reprojection and neighborhood statistics use FP32. Output RGB and current depth become the next frame’s history.

The network learns a coarse field of **filter coefficients**. Full-resolution sampling, local color bounds and recurrent blending supply the pixel detail. This division of work is part of the reported latency. [WGSL reconstruction and rejection](web/shaders/reconstruction.wgsl) · [Packed FP16 convolution](web/shaders/convolution.wgsl) · [Differentiable PyTorch model](study/model.py)

## Training and reproduction

The browser captures 24 consecutive frames for each of five seeded camera and light configurations in Relay Hall, Step Garden and Signal Yard. That yields **360 training pairs at 320 × 192**, each paired with a 160 × 96 input. The camera configurations include locked, moving and lateral-pan paths. The training loader enforces the three-scene split. Meridian Court uses separate geometry and seeds 73, 109 and 151 for locked, orbit and pan evaluation.

Each model receives 240 AdamW updates using two four-frame clips per update. Gradients propagate through the reconstructed sequence. The objective combines RGB L1, `0.18 × (1 − SSIM)`, and a temporal L1 term weighted by 0.65. The temporal term matches consecutive prediction changes to reference changes after camera reprojection. Both variants export the same packed FP16 layout for WGSL. [Training loop](study/train.py) · [Loss logs](results/training.json) · [Trained weights](models/)

The commands below reproduce the study with Python 3.11, Google Chrome and an MPS-capable Mac. Training and metric scoring also accept `--device cpu`. Capture and scoring use approximately 5 GiB of local scratch space. LPIPS downloads its SqueezeNet evaluation weights on first use.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r study/requirements.txt

python study/browser.py capture
python study/train.py
python study/browser.py parity
python study/parity.py
python study/browser.py evaluate
python study/metrics.py
python study/fast_pan.py
python study/browser.py benchmark
python study/browser.py compareTiming
python study/memory.py
python study/film.py
```

To rebuild the single-file download after changing the demo, weights or measurement tables, run `python study/package_demo.py`. Packaging uses Node.js and obtains the pinned esbuild release through npm. Run `python study/check_package.py` to compare five rendered views with the served demo and exercise the fast pan in an isolated offline copy. Opening the resulting HTML only requires the browser.

The parity check reads back all three fitted WGSL variants for locked and fast-pan training clips and compares them with FP32 PyTorch using the same exported weights. Across 48 comparisons the worst frame-mean absolute RGB difference was **0.00038**, and the worst within-frame p99 was **0.00123** on a 0–1 scale. The memory sampler uses macOS `vmmap`. Film export uses FFmpeg. [Parity results](results/parity.json) · [Capture and benchmark harness](study/runner.js)

## Limitations

- No learned frame interpolation yet. One rendered input produces one reconstructed output at the same timestamp.
- No temporal upscaling of real game captures. The study uses four synthetic raster scenes with static geometry, camera-derived motion, and a synthetic sample-budget noise model. Object animation, transparency and game-engine motion buffers are outside the evaluated workload.
- No TensorRT or CUDA path. Browser inference runs in WGSL. Offline training used PyTorch on Metal.
- Quality drops at disocclusions and during fast lateral motion. On held-out foreground pixels, mean absolute RGB error was **0.0662** where depth rejected history and **0.0213** where depth accepted it. Pixels moving over eight output pixels per frame averaged **0.0229**, compared with **0.0220** for the nearly stationary subset. These regional measurements include different surfaces. The stress view exposes the fallback at moving silhouettes.
- The timings describe one headless browser, chip and workload. The quality figures describe one held-out scene, three short camera paths and the specified noise distribution.


<details>
<summary>Header artwork</summary>

The built-in ImageGen tool produced the [silicon illustration](media/silicon.webp) for the workbench header. The comparison viewer and walkthrough show the WebGPU renderer. Visual references included [GeForce DLSS](https://www.nvidia.com/en-us/geforce/technologies/dlss/) and [Nsight Graphics](https://developer.nvidia.com/nsight-graphics).

Generation prompt

> Wide 3:1 macro product photograph for a graphics research workbench. A graphite silicon die on a black PCB, chamfered silver edges and precise electric-green circuit traces, shot from a low oblique angle. Place the chip at the right third, with clean near-black negative space on the left for a title. Restrained cinematic studio lighting, crisp etched details. No lettering or logos.

</details>
