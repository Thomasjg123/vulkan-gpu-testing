# Testing TODO

Metrics I want to add to the benchmark later. Not implemented yet.

| Metric | What it tells you | Status |
|---|---|---|
| FP16 scalar | Scalar half-precision performance | Done — `fp16.comp` |
| FP16 packed | Packed half-precision performance | Done — `fp16_packed.comp` |
| FP32 | Single-precision performance | Done — `fp32.comp` (baseline), `fp32_opt.comp` (high ILP) |
| FP64 | Double-precision performance | Done — `fp64.comp` (skips cleanly on GPUs without `shaderFloat64`) |
| BF16 | Brain floating-point performance, if supported | Done — not exposed on this card (RADV exposes `VK_KHR_shader_bfloat16` on RDNA4 only); benchmark skips cleanly |
| Memory bandwidth | How quickly data can be moved | Done — `mem_copy.comp` / `mem_read.comp` / `mem_write.comp` + `mem_benchmark.cpp` (Step 8 in the README) |

## Notes for later

- Each new arithmetic metric needs: a shader, a feature check in the benchmark,
  and a matching `fmasPerIteration` value so the TFLOPS math is right.
- FP32: same structure as `fp16.comp`, just `float`.
- FP64: needs a `shaderFloat64` check; most consumer GPUs run it at 1/16 or
  1/32 rate, so expect a much lower number.
- BF16: only run if the device reports support; skip cleanly otherwise.
- Memory bandwidth: different shape from the FMA tests — measure buffer
  copy/transfer throughput (bytes moved / time) rather than FLOPs.
  Implemented as Step 8 in the README: three device-local-VRAM modes
  (`copy`, `read`, `write`), GB/s reporting, same timestamp/repeat protocol
  as the FMA benchmark. The stride must be the grid size, not the workgroup
  size (see `rx6600xtOPT.md`, "Memory bandwidth").
- Keep the same rule as the per-card notes (`rx6600xtOPT.md`, `v620opt.md`,
  `mi25opt.md`): make sure the local size and FLOP count passed to the
  benchmark match the shader, or the result is wrong.
