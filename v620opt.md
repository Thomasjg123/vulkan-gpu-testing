# Radeon Pro V620 — packed FP16 optimization notes

How the benchmark behaves on the Radeon Pro V620 (Navi 21) in this machine:
~15.7 TFLOPS with the scalar baseline, ~44.5 TFLOPS with the packed shader.

Measured on: AMD Radeon PRO V620 (RADV NAVI21), Mesa 25.2.8, Ubuntu 24.04.
`timestampPeriod = 10 ns`. Notes for the other cards are in `rx6600xtOPT.md`
(RX 6600 XT) and `mi25opt.md` (Vega 10).

## Result

| Shader | Config | Clock | FP16 TFLOPS |
|---|---|---|---|
| `fp16.comp` (baseline, warm) | scalar `float16_t`, 8 accum, 256 threads, 6 runs | ~2412 MHz | 15.74 |
| `fp16_packed.comp` (old, warm) | `f16vec2`, 32 accum, unroll 8, 512 threads, 6 runs | ~2412 MHz | 43.42 |
| **`fp16_packed.comp` (current)** | `f16vec2`, 32 accum, unroll 8, 256 threads, inline constants | ~2412 MHz | **44.45** |

Best-of-6 after warm-up. The best single run was 44.46 TFLOPS; median-of-medians
across an interleaved A/B was 44.06.

## Hardware reference (Radeon Pro V620, Navi 21)

- 72 CUs, 4608 shading units, `gfx1030`
- DPM table in this machine tops out at 2570 MHz
- Sustained clock under a full ALU load: ~2380–2400 MHz (effective ~2412 MHz
  averaged over the run)
- Power cap 250 W; measured draw under load ~162–174 W median, ~204–214 W peak
- Theoretical FP32: `4608 × 2 × clock`
- Theoretical packed FP16: `4608 × 2 FLOP × 2 (packed) × clock`

| Clock | FP32 peak | Packed FP16 peak |
|---|---|---|
| 2400 MHz sustained | 22.12 TFLOPS | 44.24 TFLOPS |
| 2412 MHz (effective, measured) | 22.23 TFLOPS | **44.46 TFLOPS** |
| 2570 MHz DPM max | 23.69 TFLOPS | 47.37 TFLOPS |

## Why the baseline stops at ~15.7 TFLOPS

The baseline shader uses scalar `float16_t`, which on RDNA2 issues at the same
rate as an FP32 FMA — one FMA per lane per cycle, with no use of the second
FP16 lane. The ceiling is therefore the FP32 rate (~22.2 TFLOPS at the
sustained clock), not the 2:1 packed rate.

Measured 15.74 TFLOPS ≈ 71% of the 22.23 TFLOPS FP32 peak — what the 8-FMA
loop's counter/compare/branch overhead predicts. ISA check confirmed the
baseline emits **0** packed half2 FMAs.

## What we changed

The shader is shared with the other cards (`fp16_packed.comp`), so the changes
are the same; the numbers below are what they bought on this card.

1. **Packed half2 arithmetic.** `f16vec2` accumulators make the compiler emit
   `v_pk_fma_f16` (two FP16 FMAs per instruction), unlocking the 2:1 rate.
2. **32 independent accumulators.** 32 × `f16vec2` = 64 FP16 lanes in flight,
   enough ILP to hide FMA latency on Navi 21's wider 72-CU configuration.
3. **Unroll by 8.** 256 packed FMAs per loop body, so loop control is well
   under 1%.
4. **`local_size_x = 256`.** Best occupancy/register balance on this GPU.
5. **Same value for multiplier and addend.** With `multiplier = addition = 0.5`
   both operands become *inline constants*:

   ```
   v_pk_fma_f16 v1, v1, 0.5, 0.5 op_sel_hi:[1,0,0]
   ```

   Each FMA then reads only its accumulator instead of three VGPRs, removing
   two register-file reads per instruction. Measured gain on this card:
   **+1.5%** (43.42 → 44.06 median-of-medians).

   Any value works as long as it is not `1.0`; `0.5` keeps the accumulator
   finite (`x = 0.5x + 0.5` converges to `1.0`), so the result is exactly
   `2 × 32 = 64`.

## Tuning sweep (Radeon Pro V620)

Original shader (two constant VGPRs, `0.999` / `0.001`), best of runs:

| Variant | FP16 TFLOPS |
|---|---|
| 16 accum, unroll 4, 256 | 42.53 |
| 32 accum, unroll 4, 512 | 43.18 |
| 32 accum, unroll 8, 512 | 43.52 |
| 48 accum, unroll 16, 256 | 43.74 |

Inline-constant shader (`0.5` / `0.5`), interleaved 4-round A/B, 6 repeats per
run, median-of-medians:

| Variant | FP16 TFLOPS |
|---|---|
| original (two VGPR constants), 32 accum, unroll 8, 512 | 43.42 |
| **inline, 32 accum, unroll 8, 256** | **44.06** |
| inline, 32 accum, unroll 8, 512 | 43.98 |
| inline, 32 accum, unroll 16, 256 | 44.00 |
| inline, 64 accum, unroll 8, 256 | 43.99 |

Once the operands are inline constants, accumulator count, unroll and local
size are all within noise (the 18-point grid from 32/8/256 to 64/32/512 spanned
44.35–44.42 best). The 1.5% that mattered was the register-read reduction.

## Measurement: the first run is always slow

A GPU with no display attached idles at a low clock. The first dispatch spends
its first few milliseconds ramping, so a single cold run under-reports by
~25–30% on this card (the packed shader measured ~30.9 TFLOPS cold versus
~44.5 warm). `fp16_benchmark` now takes a `repeats` argument and brackets every
dispatch with its own timestamp pair:

```bash
./fp16_benchmark 3 fp16_packed.comp.spv 64 256 4096 4096 6
```

Use `best` for peak capability and `median` for sustained throughput. The
`mean` is dragged down by the first (ramping) run and is not the number to
compare.

## ISA proof

```bash
# baseline: 0
RADV_DEBUG=asm ./fp16_benchmark 3 fp16.comp.spv 8 256 2>&1 | grep -c v_pk_fma_f16

# optimized: 256 (32 accumulators x unroll 8)
RADV_DEBUG=asm ./fp16_benchmark 3 fp16_packed.comp.spv 64 256 2>&1 | grep -c v_pk_fma_f16
```

The loop body is exactly 256 `v_pk_fma_f16` plus one `s_add_u32`, one
`s_cmp_ge_u32` and one `s_branch`, all on the scalar unit. Each FMA uses inline
constants:

```
v_pk_fma_f16 v1, v1, 0.5, 0.5 op_sel_hi:[1,0,0]
```

If the optimized shader ever reports 0 packed FMAs, the driver did not pack the
`f16vec2` and performance will fall back toward the baseline.

## Why 44.5 is the ceiling (don't chase 47.4)

At the measured effective clock of ~2412 MHz the packed FP16 peak is:

```
4608 units × 2 FLOP × 2 (packed) × 2.412 GHz = 44.46 TFLOPS
```

Measured 44.45 TFLOPS is therefore ~100% of the sustained-clock peak. The
remaining gap to the 47.37 TFLOPS at the 2570 MHz DPM maximum is clock, not
code: a sustained ALU loop settles below the top DPM entry. Forcing the highest
state (root) and re-measuring is the only way to see more:

```bash
echo high | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level
# rerun the benchmark, then restore
echo auto | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level
```

The card drew ~204–214 W against a 250 W cap, so it is not power-limited at
~2400 MHz; this is the default DPM/voltage curve.

## Reproduce

```bash
glslc fp16.comp -o fp16.comp.spv
glslc fp16_packed.comp -o fp16_packed.comp.spv

g++ -O2 -std=c++17 fp16_benchmark.cpp -lvulkan -o fp16_benchmark

./fp16_benchmark 3 fp16.comp.spv 8 256 4096 4096 6
./fp16_benchmark 3 fp16_packed.comp.spv 64 256 4096 4096 6
```

Argument order: `[gpuIndex] [shader.spv] [fmasPerIteration] [localSize]
[workgroupCount] [iterations] [repeats]`.

## Display stutter

The packed run is a single ~12 ms dispatch on this card; six repeats keep the
GPU busy for ~75 ms. If a display is attached, the desktop can hitch for that
window. Expected for a saturating compute benchmark, not a bug.

Don't run the packed benchmark while gaming, recording, or on a call.

## Files touched

- `fp16_packed.comp` — packed `f16vec2`, 32 accumulators, unroll 8, 256
  threads, inline-constant operands
- `fp16_benchmark.cpp` — optional `[workgroupCount] [iterations] [repeats]`;
  per-run timestamps and best/median/mean reporting
- `README.md` — build/run steps, warm-up methodology, multi-GPU results
