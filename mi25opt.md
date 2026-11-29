# Vega 10 / MI25 — packed FP16 optimization notes

How the benchmark behaves on the Vega 10 card in this machine: ~7.5 TFLOPS with
the scalar baseline, ~20.5 TFLOPS with the packed shader. This is the card that
gains the most from inline-constant operands (+11.5%).

Measured on: AMD Radeon Graphics (RADV VEGA10), Mesa 25.2.8, Ubuntu 24.04.
`timestampPeriod = 10 ns`. Notes for the other cards are in `rx6600xtOPT.md`
(RX 6600 XT) and `v620opt.md` (Radeon Pro V620).

## Which Vega 10 is this?

Vulkan reports `AMD Radeon Graphics (RADV VEGA10)`, PCI ID `1002:6860`,
56 CUs / 3584 shading units, DPM maximum 1500 MHz, 170 W power cap. That is a
Vega 10 part with 56 of the die's 64 CUs enabled (V320/V340-class); a full
64-CU MI25 exposes 4096 shading units. The optimization notes are identical —
scale the peaks below by 64/56 if you have a full MI25.

## Result

| Shader | Config | Clock | FP16 TFLOPS |
|---|---|---|---|
| `fp16.comp` (baseline, warm) | scalar `float16_t`, 8 accum, 256 threads, 6 runs | ~1428 MHz | 7.50 |
| `fp16_packed.comp` (old, warm) | `f16vec2`, 32 accum, unroll 8, 512 threads, 6 runs | ~1428 MHz | 18.01 |
| **`fp16_packed.comp` (current)** | `f16vec2`, 32 accum, unroll 8, 256 threads, inline constants | ~1428 MHz | **20.48** |

Best-of-6 after warm-up. Median-of-medians across an interleaved A/B was 20.08;
the best single run reached 20.84.

## Hardware reference (Vega 10, 56 CU)

- 56 CUs, 3584 shading units, `RADV VEGA10`
- DPM table in this machine: 300 / 560 / 775 / 991 / 1138 / 1269 / 1350 / 1500 MHz
- Sustained clock under a full ALU load: bounces between 1350 and 1500 MHz;
  effective ~1428 MHz averaged over a run
- Power cap 170 W; measured draw under load ~164–173 W
- Theoretical FP32: `3584 × 2 × clock`
- Theoretical packed FP16: `3584 × 2 FLOP × 2 (packed) × clock`

| Clock | FP32 peak | Packed FP16 peak |
|---|---|---|
| 1350 MHz | 9.68 TFLOPS | 19.35 TFLOPS |
| 1428 MHz (effective, measured) | 10.24 TFLOPS | **20.47 TFLOPS** |
| 1500 MHz DPM max | 10.75 TFLOPS | 21.50 TFLOPS |

## Why the baseline stops at ~7.5 TFLOPS

The baseline shader uses scalar `float16_t`. On Vega 10 that issues at the same
rate as an FP32 FMA — one FMA per lane per cycle, no use of the second FP16
lane. The ceiling is the FP32 rate (~10.2 TFLOPS at the sustained clock).

Measured 7.50 TFLOPS ≈ 73% of the 10.24 TFLOPS FP32 peak; the rest is the
8-FMA loop's counter/compare/branch overhead. ISA check confirmed the baseline
emits **0** packed half2 FMAs.

## What we changed

1. **Packed half2 arithmetic.** `f16vec2` accumulators make the compiler emit
   `v_pk_fma_f16` (two FP16 FMAs per instruction), unlocking the 2:1 rate.
2. **32 independent accumulators.** 32 × `f16vec2` = 64 FP16 lanes in flight,
   enough ILP to hide FMA latency.
3. **Unroll by 8.** 256 packed FMAs per loop body, so loop control is well
   under 1%.
4. **`local_size_x = 256`.** Best occupancy/register balance on this GPU.
5. **Same value for multiplier and addend.** This is the big win on Vega 10.
   With `multiplier = addition = 0.5` both operands become *inline constants*:

   ```
   v_pk_fma_f16 v1, v1, 0.5, 0.5 op_sel_hi:[1,0,0]
   ```

   Each FMA then reads only its accumulator instead of three VGPRs. Vega 10's
   VALU is more register-file limited than RDNA2, so removing two reads per
   instruction matters much more here: **+11.5%** (18.01 → 20.08
   median-of-medians, 20.48 best).

   Any value works as long as it is not `1.0`; `0.5` keeps the accumulator
   finite (`x = 0.5x + 0.5` converges to `1.0`), so the result is exactly
   `2 × 32 = 64`.

## Tuning sweep (Vega 10)

Inline-constant shader (`0.5` / `0.5`), interleaved 4-round A/B, 6 repeats per
run, median-of-medians:

| Variant | FP16 TFLOPS |
|---|---|
| original (two VGPR constants), 32 accum, unroll 8, 512 | 18.01 |
| **inline, 32 accum, unroll 8, 256** | **20.08** |
| inline, 32 accum, unroll 8, 512 | 20.06 |
| inline, 32 accum, unroll 16, 256 | 20.04 |
| inline, 64 accum, unroll 8, 256 | 20.08 |

The 18-point grid (32–64 accumulators, unroll 8–32, local 256/512) spanned
20.36–20.48 best. As on the other cards, once the operands are inline constants
the geometry parameters are within noise; the 11.5% that mattered was the
register-read reduction.

## Measurement: the first run is always slow, and this card ramps slowly

A GPU with no display attached idles at a low clock. On this card the first
dispatch spends several milliseconds climbing from ~300–991 MHz, so a single
cold run under-reports badly (~12.8 TFLOPS cold versus ~20.5 warm).
`fp16_benchmark` now takes a `repeats` argument and brackets every dispatch
with its own timestamp pair:

```bash
./fp16_benchmark 2 fp16_packed.comp.spv 64 256 4096 4096 6
```

Because the card sits at its 170 W power cap, the clock does not settle at a
single value — it oscillates between 1350 and 1500 MHz. `best` captures the
moments at 1500 MHz, `median` captures the average, and `mean` is dragged down
by the ramping first run. Use `best` for peak capability and `median` for
sustained throughput; expect a wider spread than a card whose clock sits at a
fixed value.

## ISA proof

```bash
# baseline: 0
RADV_DEBUG=asm ./fp16_benchmark 2 fp16.comp.spv 8 256 2>&1 | grep -c v_pk_fma_f16

# optimized: 256 (32 accumulators x unroll 8)
RADV_DEBUG=asm ./fp16_benchmark 2 fp16_packed.comp.spv 64 256 2>&1 | grep -c v_pk_fma_f16
```

The loop body is exactly 256 `v_pk_fma_f16` plus one `s_add_u32`, one
`s_cmp_ge_u32` and one `s_branch`, all on the scalar unit. Each FMA uses inline
constants:

```
v_pk_fma_f16 v1, v1, 0.5, 0.5 op_sel_hi:[1,0,0]
```

If the optimized shader ever reports 0 packed FMAs, the driver did not pack the
`f16vec2` and performance will fall back toward the baseline.

## Why 20.5 is the ceiling at the stock power limit

At the measured effective clock of ~1428 MHz the packed FP16 peak is:

```
3584 units × 2 FLOP × 2 (packed) × 1.428 GHz = 20.47 TFLOPS
```

Measured 20.48 TFLOPS is therefore ~100% of the sustained-clock peak. The
remaining gap to the 21.50 TFLOPS at the 1500 MHz DPM maximum is clock, and the
clock is held back by the **170 W power cap**: the card draws 164–173 W under
load, so it throttles between 1350 and 1500 MHz rather than sitting at the top
state.

Raising the cap is the only way to see more. The stock cap is already 170 W, and
writing it requires root:

```bash
# requires root
echo high | sudo tee /sys/class/drm/card5/device/power_dpm_force_performance_level
# or raise the cap if the vBIOS allows it, then rerun the benchmark
echo auto | sudo tee /sys/class/drm/card5/device/power_dpm_force_performance_level
```

Note that forcing `high` alone will not beat the power cap; the card will still
throttle. On this machine the cap could not be raised (no passwordless root), so
20.5 TFLOPS is the measured ceiling.

## Reproduce

```bash
glslc fp16.comp -o fp16.comp.spv
glslc fp16_packed.comp -o fp16_packed.comp.spv

g++ -O2 -std=c++17 fp16_benchmark.cpp -lvulkan -o fp16_benchmark

./fp16_benchmark 2 fp16.comp.spv 8 256 4096 4096 6
./fp16_benchmark 2 fp16_packed.comp.spv 64 256 4096 4096 6
```

Argument order: `[gpuIndex] [shader.spv] [fmasPerIteration] [localSize]
[workgroupCount] [iterations] [repeats]`.

## Display stutter

This card has no display attached on this machine. If one is, the packed run is
a single ~27 ms dispatch and six repeats keep the GPU busy for ~160 ms; the
desktop can hitch for that window. Expected for a saturating compute benchmark.

Don't run the packed benchmark while gaming, recording, or on a call.

## Files touched

- `fp16_packed.comp` — packed `f16vec2`, 32 accumulators, unroll 8, 256
  threads, inline-constant operands
- `fp16_benchmark.cpp` — optional `[workgroupCount] [iterations] [repeats]`;
  per-run timestamps and best/median/mean reporting
- `README.md` — build/run steps, warm-up methodology, multi-GPU results
