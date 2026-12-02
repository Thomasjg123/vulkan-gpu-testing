# Vulkan GPU FP16 Test

Small standalone programs plus compute shaders:

| File | What it does |
|---|---|
| `gpu_detect.cpp` | Lists every Vulkan device the driver exposes: name, vendor, type, API version, memory heaps |
| `fp16.comp` | GLSL compute shader: 8 independent `float16_t` FMA chains per thread (baseline) |
| `fp16_packed.comp` | Optimized shader: packed `f16vec2` FMAs, 32 accumulators, inline-constant operands |
| `fp32.comp` | GLSL compute shader: 8 independent `float` FMA chains per thread (FP32 baseline) |
| `fp32_opt.comp` | Optimized FP32 shader: 32 `float` accumulators, unroll 8, inline-constant operands |
| `fp64.comp` | GLSL compute shader: 8 independent `double` FMA chains per thread (FP64) |
| `mem_copy.comp` | Memory shader: full buffer copy, 16-byte accesses, grid-strided |
| `mem_read.comp` | Memory shader: full read, per-thread sum into a small result buffer |
| `mem_write.comp` | Memory shader: full write, fills each element with its own index |
| `fp16_benchmark.cpp` | Builds a compute pipeline, runs a shader, times it on the GPU, prints TFLOPS |
| `mem_benchmark.cpp` | Same, for the memory shaders: reports GB/s instead of TFLOPS |
| `tune.cpp` | Generates shader variants for all four tests (fp16, fp32, fp64, memory), compiles them, sweeps the combinations with the benchmark binaries, prints ranked tables |
| `rx6600xtOPT.md` | Optimization notes and measurements for the RX 6600 XT (Navi 23) |
| `v620opt.md` | Optimization notes and measurements for the Radeon Pro V620 (Navi 21) |
| `mi25opt.md` | Optimization notes and measurements for the Vega 10 / MI25-class card |

There is no build system on purpose. Every step is a command you run yourself, so
when something fails you know exactly which step failed and what to look up.

**Read the "Expected result" under each step before running the next one.** If a
step does not print what it should, stop there and use the Troubleshooting
section. Do not skip ahead — a missing driver looks identical to a broken build
if you only look at the last command.

---

## What you need, conceptually

Four separate things. They fail independently, which is why the steps below
check them one at a time.

1. **A C++ compiler** — turns the `.cpp` files into programs.
2. **Vulkan headers and the loader library** (`vulkan/vulkan.h`, `libvulkan.so`) —
   lets the code compile and link.
3. **A Vulkan driver (ICD)** — the vendor/Mesa driver that actually talks to your
   GPU. The loader finds it through files in `/usr/share/vulkan/icd.d/`.
4. **A GLSL-to-SPIR-V compiler** (`glslc` or `glslangValidator`) — turns
   `fp16.comp` into `fp16.comp.spv`, which is the only thing the GPU can load.

Numbers 1 and 2 are ordinary dev packages. Number 3 is the one people get wrong,
and number 4 is easy to forget because the C++ still compiles without it.

---

## Step 0 — Find out what GPU you have

```bash
lspci -nn | grep -Ei 'vga|3d|display'
```

Expected result: at least one line naming your GPU, for example
`Advanced Micro Devices, Inc. [AMD/ATI] Navi 23 [Radeon RX 6600/6600 XT/6600M] [1002:73ff]`.

Note the vendor:
- `1002` = AMD
- `10de` = NVIDIA
- `8086` = Intel
- no GPU line at all = VM, container, or unusual hardware. See Troubleshooting.

You need this to pick the right driver package in Step 1.

---

## Step 1 — Install the compiler, headers, loader, driver, and shader compiler

Pick the block for your distro. Install everything in one command only because
the package manager reports missing package names clearly; the *verification* is
still done one piece at a time in Step 2.

### Debian / Ubuntu

```bash
sudo apt update
sudo apt install -y build-essential libvulkan-dev vulkan-tools mesa-vulkan-drivers glslc
```

- `build-essential` → `g++`
- `libvulkan-dev` → `vulkan/vulkan.h` and `libvulkan.so`
- `vulkan-tools` → `vulkaninfo` (used to verify the driver)
- `mesa-vulkan-drivers` → AMD (RADV) and Intel (ANV) drivers, plus llvmpipe
- `glslc` → shader compiler




### Optional but recommended: validation layers

These are not required to run, but they turn silent Vulkan misuse into loud
errors. Install now and use them if anything behaves strangely later.

```bash
# Debian/Ubuntu
sudo apt install -y vulkan-validationlayers
```

---

## Step 2 — Verify the driver is actually installed and visible

This is the most important step. Do it before building anything.

```bash
vulkaninfo --summary
```

Expected result: a `Devices:` section listing your real GPU, for example
`AMD Radeon RX 6600 XT (RADV NAVI23)`, `NVIDIA GeForce ...`, or `Intel(R) ...`.

Then check where that driver came from:

```bash
ls /usr/share/vulkan/icd.d/
```

Expected result: a JSON file matching your vendor, such as
`radeon_icd.x86_64.json`, `nvidia_icd.json`, or `intel_icd.x86_64.json`.
`lvp_icd.x86_64.json` is llvmpipe (CPU software renderer) — it is fine to have
it, but it must not be your only device.

**If `vulkaninfo` shows only `llvmpipe`**, you have no hardware driver. Stop and
go to Troubleshooting. Building and running anyway will "work" but will measure
your CPU at roughly 1% of GPU speed, which is a very confusing result.

If `vulkaninfo` is not found, Step 1 did not install `vulkan-tools`.

---

## Step 3 — Compile the shader

The C++ programs load `fp16.comp.spv` at runtime. It is not in the repo, so this
step must be done first and its output must sit next to the program you run.

```bash
glslc fp16.comp -o fp16.comp.spv
```

For the optimized shader (see `rx6600xtOPT.md`, `v620opt.md`, and `mi25opt.md`
for what it does on each card), compile it as well:

```bash
glslc fp16_packed.comp -o fp16_packed.comp.spv
```

For the FP32 and FP64 shaders:

```bash
glslc fp32.comp -o fp32.comp.spv
glslc fp32_opt.comp -o fp32_opt.comp.spv
glslc fp64.comp -o fp64.comp.spv
```

Expected result: no output, exit code 0. Confirm the file exists and is non-empty:

```bash
ls -l fp16.comp.spv
```

A SPIR-V file is a multiple of 4 bytes. A few hundred bytes to a few KB is
normal.

If `glslc` is not found, try the older equivalent:

```bash
glslangValidator -V fp16.comp -o fp16.comp.spv
```

Common failure: an error mentioning
`GL_EXT_shader_explicit_arithmetic_types_float16`. That means your `glslc` is
too old or the shader was saved with the wrong encoding. Check the version:

```bash
glslc --version
```

---

## Step 4 — Compile the device lister

Do this on its own first. It has no shader dependency, so if it fails the
problem is the compiler, headers, or linker — not the GPU.

```bash
g++ -O2 -std=c++17 gpu_detect.cpp -lvulkan -o gpu_detect
```

Expected result: no output, exit code 0, and a `gpu_detect` file appears.

Check the exit code explicitly if you are unsure:

```bash
echo $?
```

`0` means success.

Failure meanings:
- `vulkan/vulkan.h: No such file or directory` → headers missing, re-check Step 1.
- `undefined reference to vkCreateInstance` → linker cannot find the loader;
  `libvulkan-dev` / `vulkan-loader-devel` missing.
- `cannot find -lvulkan` → same as above.

---

## Step 5 — Run the device lister

```bash
./gpu_detect
```

Expected result: a list of GPUs. A healthy discrete-GPU machine looks like:

```
Detected Vulkan device(s): 2

==========================
GPU #0
==========================
name: AMD Radeon RX 6600 XT (RADV NAVI23)
VendorAMD
Device  typeDiscrete GPU
Vendor id 0x4098
Device ID: 0x29695
Vulkan api: 1.4.318

Memory Heaps:
Heap0 : 62.86GB
Heap1 : 7.98GB (device local)
```

Notes on what you are seeing:
- A heap marked `(device local)` is VRAM. That is the one you care about.
- `VendorAMD` and `Device  typeDiscrete GPU` are missing a space — cosmetic bug
  in the source, not a problem with your machine.
- The `0x` vendor/device IDs are printed in **decimal**, so `0x4098` is actually
  `0x1002` (AMD). Cosmetic bug; ignore the hex-looking prefix.
- `unknown???` as vendor usually means Mesa's software renderer
  (`vendorID 0x10005`). See Troubleshooting.
- If you only see `llvmpipe`, stop. You are not using the GPU.

---

## Step 6 — Compile the benchmark (and the tuner)

```bash
g++ -O2 -std=c++17 fp16_benchmark.cpp -lvulkan -o fp16_benchmark
```

The optional tuning tool does not link Vulkan (it only drives the benchmark
binaries), so it needs no `-lvulkan`:

```bash
g++ -O2 -std=c++17 tune.cpp -o tune
```

Expected result: no output, exit code 0 for each.

Same failure meanings as Step 4.

---

## Step 7 — Run the benchmark on the GPU you want

The program takes the GPU index as an argument. Use the index from `./gpu_detect`.

```bash
./fp16_benchmark 0
```

Expected result: the selected GPU's name, the supported floating point
widths, and a TFLOPS number:

```
Selected GPU #0
Name: AMD Radeon RX 6600 XT (RADV NAVI23)
FP16 arithmetic: Supported
FP64 arithmetic: Supported
BF16 arithmetic: not supported

========== FMA BENCHMARK ==========
GPU: AMD Radeon RX 6600 XT (RADV NAVI23)
Shader: fp16.comp.spv
Local size: 256
Workgroups: 4096
FMAs/iter/thread: 8
Invocations: 1048576
Iterations: 4096
Elapsed GPU time: 14.112 ms (best of 1)
Total operations: 68719476736
Performance: 4.869 TFLOPS
====================================
```

That is a **cold** number: the first dispatch starts while the GPU is still at
its idle clock and ramps up during the run. To measure the sustained peak, use
the `repeats` argument (see below); the card is typically 2–3x faster once the
clock has boosted.

### Optional arguments

`fp16_benchmark` accepts seven positional arguments, all optional:

```
./fp16_benchmark [gpuIndex] [shader.spv] [fmasPerIteration] [localSize]
                 [workgroupCount] [iterations] [repeats]
```

Defaults are `3`, `fp16.comp.spv`, `8`, `256`, `4096`, `4096`, `1`, which match
the baseline shader. To run the optimized packed shader and measure its
sustained rate:

```bash
./fp16_benchmark 0 fp16_packed.comp.spv 64 256 4096 4096 6
./fp16_benchmark 0 fp32.comp.spv 8 256 4096 4096 6
./fp16_benchmark 0 fp32_opt.comp.spv 32 256 4096 4096 6
./fp16_benchmark 0 fp64.comp.spv 8 256 4096 4096 6
```

`fmasPerIteration` must match what the shader does, otherwise the reported
TFLOPS is wrong: 8 for `fp16.comp`, `fp32.comp` and `fp64.comp` (8 scalar
FMAs), 32 for `fp32_opt.comp` (32 `float` accumulators), 64 for
`fp16_packed.comp` (32 `f16vec2` × 2 lanes). `localSize` must match
`local_size_x` in the shader (256 for all of them).

On a GPU that lacks `shaderFloat16`, `shaderFloat64`, or
`VK_KHR_shader_bfloat16`, the benchmark reads the shader's SPIR-V
capabilities and exits 0 with a message instead of failing at pipeline
creation — "unsupported" is a clean result, not an error.

`repeats` submits that many dispatches back-to-back with a timestamp pair
around each one. The first one warms the clock; the program prints every run
and reports the best, median and mean. `Best` is the right number for "what
can this GPU do"; `median` is the right number for "what does it sustain".

**The argument is required in practice.** The source defaults to GPU index `3`,
which does not exist on most machines. If you run `./fp16_benchmark` with no
argument and see `GPU index does not exist`, that is this bug, not your setup.
Always pass the index explicitly.

**Run it from the directory that contains `fp16.comp.spv`.** The program opens
`fp16.comp.spv` by relative path. Running it from elsewhere gives
`Could not open fp16.comp.spv` even though Step 3 succeeded.

### Measured results on this machine

Five real GPUs, same 550 GFLOP packed workload (`localSize 256`, `64` FMAs per
thread per iteration, 6 repeats). "Clock" is the sustained clock sampled during
the run; "peak at clock" is `shader units × 2 FLOP × 2 (packed) × clock`.

| GPU | CUs / shaders | Baseline | Packed | Clock | Peak at clock | Notes |
|---|---|---|---|---|---|---|
| RX 6600 XT (GPU 0) | 32 / 2048 | 7.79 | **21.87** | 2670 MHz | 21.87 | `rx6600xtOPT.md` |
| RX 6600 XT (GPU 1) | 32 / 2048 | 7.66 | **21.50** | 2623 MHz | 21.49 | `rx6600xtOPT.md` |
| RX 6600 XT (GPU 4) | 32 / 2048 | 7.73 | **21.70** | 2645 MHz | 21.67 | `rx6600xtOPT.md` |
| Radeon Pro V620 (GPU 3) | 72 / 4608 | 15.76 | **44.45** | ~2412 MHz | 44.46 | `v620opt.md` |
| Vega 10, 56 CU (GPU 2) | 56 / 3584 | 7.48 | **20.46** | ~1428 MHz | 20.47 | `mi25opt.md` |

The three RX 6600 XT cards are the same model but run at slightly different
sustained clocks, so they land at 21.5–21.9 TFLOPS. All five cards are at the
ALU limit for their actual clock; the remaining gap to the datasheet peak is
clock (DPM settles below the maximum table entry), not shader code. Each card
has its own notes file with its clocks, power cap, tuning sweep and ceiling
explanation: `rx6600xtOPT.md`, `v620opt.md`, `mi25opt.md`.

To force the highest DPM state (requires root) and re-measure:

```bash
echo high | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level
# ... rerun the benchmark ...
echo auto | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level
```

### Tuning

`tune` (from `tune.cpp`, no `-lvulkan` needed: it only drives the other
programs) generates shader variants for every test, compiles them with
`glslc` into a temp directory, and sweeps them with the same warm-up
protocol as running the benchmarks by hand:

```bash
g++ -O2 -std=c++17 tune.cpp -o tune

./tune 0                                         # all targets on GPU 0
./tune 0 --target fp16                           # fp16 packed only
./tune 3 --target fp32,mem                       # a subset
./tune 0 --target fp16 --grid 32:8:256,48:16:256,64:8:256
./tune 0 --target mem --mem-grid 128:4096,256:4096,512:2048
./tune 0 --constants two                         # old 0.999/0.001 operands
```

The four targets and their grid syntax:

- `fp16` — packed `f16vec2` variants of `fp16_packed.comp`. Grid entries are
  `ACC:UNROLL:LOCAL`; ACC is the number of `f16vec2` accumulators, so the
  benchmark's `fmasPerIteration` is `2*ACC`.
- `fp32` — the same shape with scalar `float` accumulators (variants of
  `fp32_opt.comp`); `fmasPerIteration = ACC`.
- `fp64` — the same shape with scalar `double` accumulators (high-ILP
  variants of `fp64.comp`); `fmasPerIteration = ACC`. Skips cleanly on GPUs
  without `shaderFloat64`.
- `mem` — `mem_copy`/`mem_read`/`mem_write` regenerated with each grid's
  `local_size_x`. Grid entries are `LOCAL:WORKGROUPS`, one ranked table per
  mode; buffer size comes from `--buffer-mb` (2048 by default).

The default FMA grid is `32:8:256,32:8:512,32:16:256,48:8:256,64:8:256`;
`--rounds` (default 2) repeats the whole grid in shuffled order and
`--repeats` (default 6) sets the back-to-back dispatches per measurement.
UNROLL must divide `--iterations`. A variant that fails (e.g. a local size
the driver rejects) prints an ERROR line and the sweep continues.

The repository shaders are never modified; generated variants live in the
temp directory (`--keep` keeps the whole thing). Each target's winner is also
copied to a stable name — `tune-best-<target>.spv` and `.comp` in the system
temp dir (e.g. `/tmp/tune-best-fp16.spv`) — and the final table prints a
re-run command for it, so you can benchmark or inspect the winner after the
sweep without passing `--keep`.

Sanity checks on the number:
- Software renderer (llvmpipe): roughly `0.01–0.1 TFLOPS`.
- Real discrete GPU: several TFLOPS. A 2–3 order-of-magnitude gap from the CPU
  entry is the signal that you really hit the GPU.
- This shader uses scalar `float16_t`, not packed `f16vec2`, so on many GPUs it
  runs at the same rate as FP32. It measures half-precision *instruction*
  throughput, not the 2× packed rate some datasheets quote.
- A cold single run is much slower than the sustained rate. On the RX 6600 XT
  above, `./fp16_benchmark 0` reports ~3.5 TFLOPS, while the same shader with
  `repeats = 6` reports ~7.8 TFLOPS. Always compare numbers taken the same way.

---

## Step 8 — Memory bandwidth (VRAM)

The FMA benchmarks measure compute. This one measures how quickly data can be
moved: device-local VRAM read, write, and copy throughput in GB/s, not FLOPs.
It is the "memory bandwidth" row in `TESTING-TODO.md`.

Same shape as the FMA benchmark: one program, one mode, one shader per test.
Two device-local buffers of `bufferSizeMB` each are allocated (2 GB by
default) and each shader touches every element exactly once:

| Shader | Mode | What moves per dispatch |
|---|---|---|
| `mem_copy.comp` | `copy` | one full read + one full write (2 × buffer) |
| `mem_read.comp` | `read` | one full read + one uint result store per thread |
| `mem_write.comp` | `write` | one full write (buffer) |

Each iteration moves 16 bytes (four `uint`s) and the threads stride by the
**total thread count** (workgroups × local size), so access is fully
coalesced and no element is touched twice. Using the local workgroup size as
the stride instead is a real trap — threads from different workgroups then
overwrite each other's elements and the number reported is nonsense. See
`rx6600xtOPT.md` for how that looks.

The read test cannot simply discard the data (the compiler would delete the
loads), so each thread accumulates a sum and stores it — one uint per thread,
negligible against a 2 GB read. The write test stores to a storage buffer,
which is a side effect the compiler cannot remove, so no dummy read is
needed.

### Compile

```bash
glslc mem_copy.comp  -o mem_copy.comp.spv
glslc mem_read.comp  -o mem_read.comp.spv
glslc mem_write.comp -o mem_write.comp.spv

g++ -O2 -std=c++17 mem_benchmark.cpp -lvulkan -o mem_benchmark
```

### Run

```
./mem_benchmark [gpuIndex] [shader.spv] [mode] [bufferSizeMB] [localSize]
                [workgroupCount] [repeats]
```

Defaults: `0`, `mem_copy.comp.spv`, `copy`, `2048`, `256`, `4096`, `1`.
`localSize` must match `local_size_x` in the shader (256 for all three).
The program refuses a shader/mode pair that does not match: the shader file
name must contain the mode (`mem_copy.comp.spv`, `mem_read.comp.spv`,
`mem_write.comp.spv`), and the bindings the shader declares must match the
mode exactly (copy and read: `0,1`; write: `1`). The binding check alone
cannot tell `mem_copy` from `mem_read` (both declare `0,1`), which is why the
name is checked too — without it, the copy shader run in `read` mode reports
~half the real bus rate and the read shader in `copy` mode reports ~double
it (above the datasheet peak, which is how you would spot it today). A wrong
pairing is an error message, not a wrong number. As with the FMA benchmark, use `repeats = 6` to warm the
memory clock; a single cold dispatch under-reports:

```bash
./mem_benchmark 0 mem_copy.comp.spv copy 2048 256 4096 6
./mem_benchmark 0 mem_read.comp.spv read 2048 256 4096 6
./mem_benchmark 0 mem_write.comp.spv write 2048 256 4096 6
```

Expected output (excerpt):

```
========== MEMORY BENCHMARK ==========
GPU: AMD Radeon RX 6600 XT (RADV NAVI23)
Shader: mem_copy.comp.spv
Mode: copy
Buffer size: 2048 MB x 2 (device local)
Local size: 256
Workgroups: 4096
Invocations: 1048576
Bytes moved/dispatch: 4294967296 (read 2147483648 + write 2147483648)
Runs: 6
  run 1: 21.632 ms  198.548 GB/s
  run 2: 21.071 ms  203.830 GB/s
  ...
  run 6: 19.954 ms  215.240 GB/s
Elapsed GPU time: 19.954 ms (best of 6)
Bandwidth: 215.240 GB/s
Best / median / mean: 215.240 / 204.568 / 205.218 GB/s
========================================
```

`Bandwidth` counts read + write bytes. A copy at 256 GB/s moves 256 GB of
raw data; the bus carries that as 128 GB read + 128 GB write.

### Measured on this machine (RX 6600 XT, 2 GB buffers, 6 repeats)

The RX 6600 XT is 128-bit GDDR6 at 16 Gbps: `16 Gbps / 8 × 128 bit =
256 GB/s` peak.

| Mode | Best | Median | vs 256 GB/s |
|---|---|---|---|
| `read` | 258.0 | 252.5 | ~100% |
| `write` | 218.7 | 207.8 | 85% |
| `copy` | 215.2 | 204.6 | 84% |

A read at the datasheet peak is the number to trust as "the bus". A copy is
simultaneous read + write on the same bus and normally lands in the 80–90%
range; write-only sits between the two.

### Sanity checks

- The run needs `2 × bufferSizeMB` of device-local VRAM. The program sums
  the device-local heaps and fails with a message if the buffers do not fit
  (this card has 7.98 GB: 2048 MB × 2 fits, 4096 MB × 2 does not).
- llvmpipe (software): single-digit GB/s, many times slower than any real
  GPU. Same rule as the FMA sanity check — a 2–3 order-of-magnitude gap from
  the CPU entry is the signal that you hit the GPU.
- Mode/shader mismatch and a buffer that does not fit are clean error
  messages, not wrong numbers.

---

## Troubleshooting

Find your symptom and check that one thing.

**`vulkaninfo` shows only llvmpipe / `unknown???` vendor in `gpu_detect`**
Your hardware driver is missing. Check the ICD directory and install the right
package: AMD/Intel → `mesa-vulkan-drivers`; NVIDIA → proprietary driver. Then
re-run Step 2. Do not trust benchmark numbers until a real GPU appears.

**`vkCreateInstance` fails or `vulkaninfo` errors with a loader problem**
The loader exists but found no usable ICD. Run with debug output to see what it
tries:

```bash
VK_LOADER_DEBUG=all ./gpu_detect
```

**`glslc: command not found`**
Package is `glslc` on Debian/Ubuntu, `glslc` from `shaderc` on Fedora/Arch.
Alternatively use `glslangValidator` (Step 3).

**`Could not open fp16.comp.spv`**
Either Step 3 was skipped, or you are running from a different directory than the
one containing the `.spv`. Check with `ls fp16.comp.spv`.

**`GPU index does not exist`**
You passed an index that `./gpu_detect` did not list, or you passed none and hit
the default of `3`. Use an index from Step 5.

**`This shader requires FP16/FP64/BF16, which this GPU does not support`**
Exit code 0, not an error: the benchmark read the shader's SPIR-V
capabilities and found a floating point width the device lacks (no
`shaderFloat16`, `shaderFloat64`, or `VK_KHR_shader_bfloat16`).
"Unsupported" is a valid measurement result for that metric on this GPU. To
measure it, use another GPU index or machine; there is nothing to fix here.

**`No timestamp-capable compute queue found`**
Rare, but some drivers do not expose timestamps on compute queues. There is no
workaround in this code; it needs GPU timestamps to measure anything.

**Permission denied opening the GPU device**
Add your user to the `video` and `render` groups, then log out and back in:

```bash
sudo usermod -aG video,render "$USER"
```

**NVIDIA: `vulkaninfo` works but `gpu_detect` does not see the card**
Confirm `/usr/share/vulkan/icd.d/nvidia_icd.json` exists. If you are on a laptop
with hybrid graphics, the NVIDIA GPU may only be exposed on demand; use
`__NV_PRIME_RENDER_OFFLOAD=1 ./fp16_benchmark 0` or check `vulkaninfo` for both
devices.

**WSL2**
The loader is under `/usr/lib/wsl/lib` and the ICD is provided by the Windows
driver. If nothing is found, point the loader at the WSL ICD:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/dzn_icd.x86_64.json ./gpu_detect
```

Also ensure the Windows-side GPU driver supports WSL (recent AMD/NVIDIA/Intel
drivers do).

**No X/Wayland session (SSH, server, container)**
This code creates no window and no surface, so it runs fine headless. If it fails
only over SSH, the issue is device permissions (see above), not the display.

**Validation layers**
To get loud errors instead of silent misbehaviour, run with them enabled after
installing from Step 1:

```bash
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./fp16_benchmark 0
```

The program does not enable layers itself; this environment variable forces the
loader to.

---

## Quick reference (the whole happy path)

Only use this once you have done the steps above at least once and know each one
passes.

```bash
# 1. driver check
vulkaninfo --summary

# 2. shaders
glslc fp16.comp -o fp16.comp.spv
glslc fp16_packed.comp -o fp16_packed.comp.spv
glslc fp32.comp -o fp32.comp.spv
glslc fp32_opt.comp -o fp32_opt.comp.spv
glslc fp64.comp -o fp64.comp.spv
glslc mem_copy.comp -o mem_copy.comp.spv
glslc mem_read.comp -o mem_read.comp.spv
glslc mem_write.comp -o mem_write.comp.spv

# 3. programs
g++ -O2 -std=c++17 gpu_detect.cpp -lvulkan -o gpu_detect
g++ -O2 -std=c++17 fp16_benchmark.cpp -lvulkan -o fp16_benchmark
g++ -O2 -std=c++17 mem_benchmark.cpp -lvulkan -o mem_benchmark
g++ -O2 -std=c++17 tune.cpp -o tune

# 4. list devices, then benchmark the one you want
./gpu_detect
./fp16_benchmark 0 fp16.comp.spv 8 256 4096 4096 6          # FP16 baseline (~7.8 TFLOPS)
./fp16_benchmark 0 fp16_packed.comp.spv 64 256 4096 4096 6  # FP16 packed (~21.9 TFLOPS)
./fp16_benchmark 0 fp32.comp.spv 8 256 4096 4096 6          # FP32 baseline (~7.6 TFLOPS)
./fp16_benchmark 0 fp32_opt.comp.spv 32 256 4096 4096 6     # FP32 high-ILP (~10.7 TFLOPS)
./fp16_benchmark 0 fp64.comp.spv 8 256 4096 4096 6          # FP64 (~0.66 TFLOPS, 1/16 rate)

# 5. memory bandwidth
./mem_benchmark 0 mem_copy.comp.spv copy 2048 256 4096 6    # (~215 GB/s)
./mem_benchmark 0 mem_read.comp.spv read 2048 256 4096 6    # (~258 GB/s)
./mem_benchmark 0 mem_write.comp.spv write 2048 256 4096 6  # (~219 GB/s)

# 6. sweep the tunables (all targets; see the Tuning section)
./tune 0                                             # all four targets
./tune 0 --target fp16                               # one target
```

The trailing `6` is `repeats`: back-to-back dispatches with the best one
reported. Without it a single cold dispatch under-reports by 2–3x on a GPU that
idles at a low clock.
