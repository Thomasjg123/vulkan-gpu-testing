# RX 6600 XT — packed FP16 optimization notes

How the benchmark went from ~3.5 TFLOPS (cold, scalar) to ~21.9 TFLOPS
(sustained, packed) on an RX 6600 XT, and what was left on the table.

Measured on: AMD Radeon RX 6600 XT (RADV NAVI23), Mesa 25.2.8, Ubuntu 24.04.
`timestampPeriod = 10 ns`. Notes for the other cards in this machine are in
`v620opt.md` (Radeon Pro V620) and `mi25opt.md` (Vega 10).

## Result

| Shader | Config | Clock | FP16 TFLOPS |
|---|---|---|---|
| `fp16.comp` (baseline, cold) | scalar `float16_t`, 8 accum, 256 threads, 1 run | idle → boost | 3.47 |
| `fp16.comp` (baseline, warm) | same, 6 back-to-back runs | 2670 MHz | 7.79 |
| `fp16_packed.comp` (old, cold) | `f16vec2`, 32 accum, unroll 8, 512 threads, 1 run | idle → boost | 17.7 |
| `fp16_packed.comp` (old, warm) | same, 6 runs | 2670 MHz | 21.59 |
| **`fp16_packed.comp` (current)** | `f16vec2`, 32 accum, unroll 8, 256 threads, inline constants | 2670 MHz | **21.87** |

Run-to-run spread after warm-up is under 0.3%. This machine has three RX 6600 XT
cards; they land at 21.5–21.9 TFLOPS depending on their sustained clock.

## Hardware reference (RX 6600 XT, Navi 23)

- 32 CUs, 2048 shading units, `gfx1030`
- Base clock 1968 MHz, Game clock 2359 MHz, Boost clock 2589 MHz
- DPM table in this machine tops out at 2900 MHz
- Power cap 135 W (measured draw during the run: ~103 W)
- Theoretical FP32: `2048 × 2 × clock`
- Theoretical packed FP16: `2048 × 2 FLOP × 2 (packed) × clock`

| Clock | FP32 peak | Packed FP16 peak |
|---|---|---|
| 1968 MHz base | 8.06 TFLOPS | 16.12 TFLOPS |
| 2359 MHz game | 9.66 TFLOPS | 19.33 TFLOPS |
| 2589 MHz boost | 10.60 TFLOPS | 21.21 TFLOPS |
| 2670 MHz sustained (measured) | 10.94 TFLOPS | **21.87 TFLOPS** |
| 2900 MHz DPM max | 11.88 TFLOPS | 23.76 TFLOPS |

## Why the baseline stops at ~7.8 TFLOPS

The baseline shader uses scalar `float16_t`:

```glsl
float16_t a = ...;
a = fma(a, multiplier, addition);
```

On RDNA2 a scalar half FMA executes at the same rate as an FP32 FMA. It does not
use the second FP16 lane, so the hard ceiling is the FP32 rate (~10.9 TFLOPS at
2670 MHz), not the 2:1 FP16 rate. The loop also does 8 FMAs plus
counter/compare/branch overhead, so ~70% of the FP32 rate is expected.

Measured 7.79 TFLOPS ≈ 71% of the 10.94 TFLOPS FP32 peak at the sustained
clock. ISA check confirmed the baseline emits **0** packed half2 FMAs.

## What we changed

1. **Packed half2 arithmetic.** Accumulators are `f16vec2` instead of
   `float16_t`. The compiler emits `v_pk_fma_f16`, which does two FP16 FMAs per
   instruction. This is what unlocks the 2:1 rate.
2. **32 independent accumulators.** 32 × `f16vec2` = 64 FP16 lanes in flight,
   enough ILP to hide FMA latency without exhausting registers.
3. **Unroll the loop by 8.** 8 × 32 = 256 packed FMAs per loop body, so the
   counter/compare/branch is amortized to well under 1%.
4. **`local_size_x = 256`.** Best occupancy/register balance on this GPU.
   (512 is within 0.2%; 128 is clearly worse.)
5. **Same value for multiplier and addend.** This is the one non-obvious win.
   With `multiplier = addition = 0.5`, the AMD compiler encodes both operands
   as *inline constants* instead of loading two VGPRs:

   ```
   v_pk_fma_f16 v1, v1, 0.5, 0.5 op_sel_hi:[1,0,0]
   ```

   Each FMA now reads only its accumulator, instead of three VGPRs. That
   removes two register-file reads (and the bank-conflict stalls they cause)
   per instruction. Measured gain on this card: **+1.6%**.

   Any value works as long as it is not `1.0` (which would fold the FMA into an
   add). `0.5` keeps the accumulator finite: `x = 0.5x + 0.5` converges to
   `1.0`, so the result is exactly `2 × 32 = 64`.

Core of `fp16_packed.comp`:

```glsl
layout(local_size_x = 256) in;
...
f16vec2 acc0 = f16vec2(0.1, 0.2);
...  // acc0 .. acc31
f16vec2 multiplier = f16vec2(0.5);
f16vec2 addition = f16vec2(0.5);

for (uint iter = 0; iter < params.iterations; iter += 8)
{
    acc0 = fma(acc0, multiplier, addition);
    ...  // 32 accumulators
    // repeated 8 times total = 256 packed FMAs
}
```

FLOP accounting for the benchmark: 32 `f16vec2` × 2 lanes = **64 scalar FMAs
per thread per iteration**, i.e. pass `64` as `fmasPerIteration`.

## Measurement: the first run is always slow

The original benchmark submitted exactly one dispatch. A GPU with no display
attached sits in a low-power state between runs, so that dispatch spends its
first few milliseconds ramping the clock and the reported average is 15–40%
low. This was the source of most of the historical "19.4 is the ceiling"
confusion: 19.4 was a warm-clock measurement and 17.9 was a cold one.

`fp16_benchmark` now accepts a `repeats` argument and brackets every dispatch
with its own timestamp pair:

```bash
./fp16_benchmark 0 fp16_packed.comp.spv 64 256 4096 4096 6
```

```
  run 1: 60.4 ms  18.2 TFLOPS   <- clock ramp
  run 2: 50.9 ms  21.6 TFLOPS
  run 3: 50.9 ms  21.6 TFLOPS
  ...
Best / median / mean: 21.6 / 21.6 / 21.0 TFLOPS
```

Use `best` for peak capability and `median` for sustained throughput.

## Tuning sweep (best of runs, RX 6600 XT)

Inline-constant shader (`0.5` / `0.5`), interleaved 4-round A/B, 6 repeats per
run. Values are median-of-medians:

| Variant | FP16 TFLOPS |
|---|---|
| original (two VGPR constants), 32 accum, unroll 8, 512 | 21.52 |
| **inline, 32 accum, unroll 8, 256** | **21.87** |
| inline, 32 accum, unroll 8, 512 | 21.83 |
| inline, 32 accum, unroll 16, 256 | 21.83 |
| inline, 64 accum, unroll 8, 256 | 21.84 |

Once the operands are inline constants, accumulator count, unroll and local
size are all within noise; the 1.6% that mattered was the register-read
reduction. A wider sweep of 16–64 accumulators, unroll 4–32 and local size
128–1024 confirmed the same thing: 32 / 8 / 256 is a good default but any
sensible combination is within ~0.3%.

### Measurement trap to remember

Early in the original sweep, 64- and 128-thread runs looked like 33 and
18.7 TFLOPS. Those were **wrong**: `fp16_benchmark.cpp` originally hardcoded
`WORKGROUP_SIZE = 256`, so it over-counted invocations (and therefore FLOPs)
when the shader used fewer threads. The benchmark now takes the local size as
an argument so the FLOP count matches the shader. Always make sure
`local_size_x` in the shader equals the local size passed to the benchmark.

The second trap is the cold clock, described above.

## ISA proof

`RADV_DEBUG=asm` dumps the compiled shader. Count packed FMAs:

```bash
# baseline: 0
RADV_DEBUG=asm ./fp16_benchmark 0 fp16.comp.spv 8 256 2>&1 | grep -c v_pk_fma_f16

# optimized: 256 (32 accumulators x unroll 8)
RADV_DEBUG=asm ./fp16_benchmark 0 fp16_packed.comp.spv 64 256 2>&1 | grep -c v_pk_fma_f16
```

The current shader's loop body is exactly 256 `v_pk_fma_f16` plus one
`s_add_u32`, one `s_cmp_ge_u32` and one `s_branch` (all on the scalar unit).
Each FMA uses inline constants:

```
v_pk_fma_f16 v1, v1, 0.5, 0.5 op_sel_hi:[1,0,0]
```

If the optimized shader ever reports 0 packed FMAs, the driver did not pack the
`f16vec2` and performance will fall back toward the baseline.

## Why 21.9 is the ceiling (don't chase 23.8)

At the **sustained clock of 2670 MHz** the packed FP16 peak is:

```
2048 units × 2 FLOP × 2 (packed) × 2.670 GHz = 21.87 TFLOPS
```

Measured 21.87 TFLOPS is therefore 100% of the sustained-clock peak. The
remaining gap to the 23.76 TFLOPS at the 2900 MHz DPM maximum is clock, not
code: a sustained ALU loop settles below the top DPM entry. Forcing the highest
state (root) and re-measuring is the only way to see more:

```bash
echo high | sudo tee /sys/class/drm/card3/device/power_dpm_force_performance_level
# rerun the benchmark, then restore
echo auto | sudo tee /sys/class/drm/card3/device/power_dpm_force_performance_level
```

The card drew ~103 W during the run against a 135 W cap, so it is not
power-limited at 2670 MHz; this is the default DPM/voltage curve.

## Reproduce

```bash
glslc fp16.comp -o fp16.comp.spv
glslc fp16_packed.comp -o fp16_packed.comp.spv

g++ -O2 -std=c++17 fp16_benchmark.cpp -lvulkan -o fp16_benchmark

# baseline (cold vs warm)
./fp16_benchmark 0 fp16.comp.spv 8 256
./fp16_benchmark 0 fp16.comp.spv 8 256 4096 4096 6

# optimized
./fp16_benchmark 0 fp16_packed.comp.spv 64 256 4096 4096 6
```

Argument order: `[gpuIndex] [shader.spv] [fmasPerIteration] [localSize]
[workgroupCount] [iterations] [repeats]`.

## Display stutter

With 256 threads the packed run is a single ~25 ms dispatch; six repeats keep
the GPU busy for ~150 ms. During that window the compositor cannot get GPU
time, so the desktop visibly hitches. This is expected for a saturating
compute benchmark, not a bug.

Knobs if you want a shorter run (`fp16_benchmark.cpp`):

```cpp
constexpr uint32_t WORKGROUP_COUNT = 4096;  // total threads = this x localSize
constexpr uint32_t ITERATIONS = 4096;       // work per thread
```

Runtime scales roughly linearly with either. You can also override them on the
command line (`workgroupCount`, `iterations`).

Don't run the packed benchmark while gaming, recording, or on a call.

## FP32 and FP64 numbers (measured 2026-11-30)

Same two-shader structure as FP16: an 8-chain baseline (`fp32.comp`, plain
`float`, same layout as `fp16.comp`) and a 32-chain high-ILP shader
(`fp32_opt.comp`, same tuning as `fp16_packed.comp`).

| Shader | Config | FP32 TFLOPS |
|---|---|---|
| `fp32.comp` (baseline) | `float`, 8 accum, 256 threads, 0.999/0.001 | 7.61 |
| `fp32_opt.comp` (high ILP) | `float`, 32 accum, unroll 8, 256 threads, inline constants | 10.75 |

The baseline lands at 7.61, essentially identical to the scalar FP16
baseline (7.65): scalar FP16 runs at the FP32 rate on Navi 23, and both
8-chain shaders are latency-bound at ~70% of the ALU rate.

The 32-chain shader reaches 10.75 = 98.8% of `2048 × 2 × 2.655 GHz`, the
sustained-clock peak measured with `rocm-smi` during the run. It saturates
the FP32 pipe, so this is the card's true FP32 ceiling under the default DPM
curve (slightly above the 10.60 TFLOPS spec-boost figure at 2589 MHz).
Packed FP16 at 21.4–21.9 is exactly 2x that, as the 2:1 rate predicts, so
the four numbers mutually confirm the clock and the unit model.

### FP64

| Shader | Config | FP64 TFLOPS |
|---|---|---|
| `fp64.comp` | `double`, 8 accum, 256 threads, 0.999/0.001 | 0.662 |

RADV exposes `shaderFloat64` on NAVI 23, and the ISA contains real
`v_fma_f64` / `v_add_f64` instructions — this is hardware FP64, not
emulation. Measured 0.662 is 98.6% of the measured FP32 peak divided by 16
(10.746 / 16 = 0.672): the card runs FP64 at exactly the 1/16 rate the TODO
predicted for consumer parts.

The 8-chain baseline saturates the pipe because a 1/16-rate unit needs
1/16th the ILP to stay busy: the same shape that is latency-bound at ~71%
on the FP32 pipe reaches ~99% here, so no high-ILP FP64 variant is needed.

On a GPU without `shaderFloat64` the benchmark reads the shader's SPIR-V
`OpCapability Float64` and exits 0 with a message instead of failing at
pipeline creation.

### BF16

Not measured: this card does not expose `VK_KHR_shader_bfloat16` (checked
with `vulkaninfo`; 188 device extensions, no bfloat16). RADV landed the
extension in Mesa 25.2 but only enables it on RDNA4 (GFX12) — RDNA3 was left
disabled over precision issues — so RDNA2 like this card is not exposed at
all. The local toolchain also predates it: Vulkan headers are v275 (API
1.3.275) and `glslc` is 2023.8, while `SPV_KHR_bfloat16` was ratified for
Vulkan 1.4.311 in 2025, so no bf16 shader exists in this repo and one cannot
even be compiled here.

The benchmark still handles it symmetrically to FP16/FP64: it prints
`BF16 arithmetic: not supported`, and given a shader that declares the
SPV_KHR_bfloat16 capabilities (5116-5118, not in the local `spirv.h`) on a
device lacking the extension it exits 0 with a message. The skip path was
verified with a synthetic 28-byte `.spv` carrying only
`OpCapability BFloat16TypeKHR`.

**FMA-count trap (hit while writing `fp32_opt.comp`).** The first version had
7 unrolled blocks (224 FMAs per loop body) instead of 8 (256), but the
benchmark was still passed `32` FMAs/iteration. It reported 12.29 TFLOPS —
113% of the ALU peak at the sustained clock, which is physically impossible.
A number above `units × 2 × clock` is a FLOP-count bug, not a fast GPU:
check `grep -c 'fma('` in the shader (and the ISA dump: 256
`v_fma_f32 vN, vN, 0.5, 0.5`) before believing it. After the fix the same
command reports 10.75.

## Memory bandwidth (measured 2026-11-30)

`mem_benchmark.cpp` + `mem_copy.comp` / `mem_read.comp` / `mem_write.comp`:
two device-local 2 GB buffers, every element touched exactly once,
timestamped repeats like the FMA benchmark.

Hardware: 128-bit GDDR6 at 16 Gbps → `16 Gbps / 8 × 128 bit = 256 GB/s`
peak.

| Mode | Best | Median | vs 256 GB/s |
|---|---|---|---|
| `mem_read.comp` | 258.0 | 252.5 | ~100% |
| `mem_write.comp` | 218.7 | 207.8 | 85% |
| `mem_copy.comp` | 215.2 | 204.6 | 84% |

Read hits the datasheet peak, so the bus is the reference: write-only is 85%
of it and the simultaneous read+write copy is 84%. That pattern (read ≈
peak, copy ≈ 80–90%) is what a healthy 128-bit GDDR6 part looks like.

### Stride trap (hit while writing the shaders)

The first version of the shaders strided by `gl_WorkGroupSize.x` (256, the
local size) instead of `gl_NumWorkGroups.x * gl_WorkGroupSize.x` (the grid
size). With a local-size stride, thread N and thread N + localSize both
cover the same elements, so each element is written (or read) by as many
threads as there are workgroups. The data still checks out — a copy of a
pattern onto itself is idempotent — but the GPU does up to `workgroups`
times the real work, so the reported GB/s is meaningless in either
direction (the 64 MB buffer measured "0.15 GB/s" while the bus was actually
saturating). The grid-size stride makes the work exactly one pass. Same
family as the FMA-count trap above: if a memory number is far off the
datasheet peak, check the loop coverage before checking anything else.

### Write-shader trap (binding convention)

`mem_write.comp` originally declared its destination at binding 0, while the
benchmark binds the read source at 0 and the destination at 1. The write
silently went into the source buffer and any readback of the destination
saw untouched memory. All three shaders now use the same convention:
binding 0 = read source, binding 1 = write destination, and the benchmark
refuses a shader whose declared bindings do not match the requested mode.

## Files touched

- `mem_copy.comp`, `mem_read.comp`, `mem_write.comp` — device-local VRAM
  bandwidth shaders (grid-strided 16-byte accesses)
- `mem_benchmark.cpp` — memory bandwidth benchmark, GB/s reporting,
  SPIR-V binding check, device-local heap check
- `fp16_packed.comp` — packed `f16vec2`, 32 accumulators, unroll 8, 256
  threads, inline-constant operands
- `fp32.comp`, `fp32_opt.comp` — FP32 baseline and 32-chain high-ILP shader
- `fp64.comp` — FP64 baseline (8 `double` chains)
- `fp16_benchmark.cpp` — optional `[workgroupCount] [iterations] [repeats]`;
  per-run timestamps and best/median/mean reporting; FP16/FP64/BF16 feature
  query with a clean skip when the shader needs a width the GPU lacks
- `TESTING-TODO.md` — per-metric status
- `.gitignore` — ignore all `*.spv`
- `README.md` — build/run steps, warm-up methodology, multi-GPU results
