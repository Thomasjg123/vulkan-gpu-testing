#!/usr/bin/env python3
"""Generate and sweep fp16_packed.comp variants.

Compiles GLSL variants with glslc into a temp directory, runs fp16_benchmark
with the warm-up (repeats) mode, and prints a ranked table. The repository
shader is never modified.

Usage:
    python3 tune.py <gpuIndex> [--rounds 2] [--repeats 6]
                    [--grid 32:8:256,32:8:512,64:8:256]
                    [--constants inline|two]

Grid entries are ACC:UNROLL:LOCAL. ACC is the number of f16vec2 accumulators
(so fmasPerIteration = 2*ACC). UNROLL must divide --iterations (default 4096).

Examples:
    python3 tune.py 0                       # default grid, RX 6600 XT
    python3 tune.py 3 --grid 32:8:256,48:16:256,64:8:256
    python3 tune.py 0 --constants two       # old 0.999/0.001 operands
"""
import argparse
import os
import random
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def make_shader(acc, unroll, local, mult, add):
    lines = [
        "#version 450",
        "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require",
        "",
        f"layout(local_size_x = {local}) in;",
        "",
        "layout(set = 0, binding = 0, std430) buffer Results {",
        "\tfloat result[];",
        "};",
        "",
        "layout(push_constant) uniform Parameters {",
        "\tuint iterations;",
        "} params;",
        "",
        "void main()",
        "{",
        "\tuint id = gl_GlobalInvocationID.x;",
        "",
    ]
    for i in range(acc):
        x = 0.100 + (i % 20) * 0.037
        y = 0.200 + (i % 20) * 0.041
        lines.append(f"\tf16vec2 acc{i} = f16vec2({x:.3f}, {y:.3f});")
    lines += [
        "",
        f"\tf16vec2 multiplier = f16vec2({mult});",
        f"\tf16vec2 addition = f16vec2({add});",
        "",
        f"\tfor (uint iter = 0; iter < params.iterations; iter += {unroll})",
        "\t{",
    ]
    for _ in range(unroll):
        for i in range(acc):
            lines.append(f"\t\tacc{i} = fma(acc{i}, multiplier, addition);")
    lines += ["\t}", ""]
    lines.append("\tf16vec2 sum = " + " + ".join(f"acc{i}" for i in range(acc)) + ";")
    lines.append("\tresult[id] = float(sum.x + sum.y);")
    lines.append("}")
    return "\n".join(lines) + "\n"


def build(tmpdir, name, source):
    glsl = os.path.join(tmpdir, name + ".comp")
    spv = os.path.join(tmpdir, name + ".spv")
    with open(glsl, "w") as f:
        f.write(source)
    result = subprocess.run(["glslc", glsl, "-o", spv],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"glslc failed for {name}:\n{result.stderr}")
    return spv


def run_one(args, spv, acc, local):
    cmd = [os.path.join(HERE, "fp16_benchmark"), str(args.gpu), spv,
           str(2 * acc), str(local), str(args.workgroups),
           str(args.iterations), str(args.repeats)]
    result = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                            timeout=300)
    if result.returncode != 0:
        return None, result.stderr.strip() or "benchmark failed"
    match = re.search(
        r"Best / median / mean: ([0-9.]+) / ([0-9.]+) / ([0-9.]+)",
        result.stdout)
    if match:
        return tuple(float(v) for v in match.groups()), None
    match = re.search(r"(?:FP16 )?Performance: ([0-9.]+) TFLOPS",
                      result.stdout)
    if match:
        value = float(match.group(1))
        return (value, value, value), None
    return None, "could not parse benchmark output"


def parse_grid(text, iterations):
    grid = []
    for item in text.split(","):
        parts = item.strip().split(":")
        if len(parts) != 3:
            raise SystemExit(f"bad grid entry {item!r}, expected ACC:UNROLL:LOCAL")
        acc, unroll, local = (int(p) for p in parts)
        if iterations % unroll != 0:
            raise SystemExit(f"unroll {unroll} does not divide iterations {iterations}")
        grid.append((acc, unroll, local))
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gpu", type=int, help="Vulkan GPU index from ./gpu_detect")
    parser.add_argument("--rounds", type=int, default=2,
                        help="repeat the whole grid this many times (default 2)")
    parser.add_argument("--repeats", type=int, default=6,
                        help="back-to-back dispatches per measurement (default 6)")
    parser.add_argument("--workgroups", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=4096)
    parser.add_argument("--grid", default="32:8:256,32:8:512,32:16:256,"
                                          "48:8:256,64:8:256",
                        help="comma-separated ACC:UNROLL:LOCAL list")
    parser.add_argument("--constants", choices=("inline", "two"), default="inline",
                        help="inline = 0.5/0.5 (current shader), two = old 0.999/0.001")
    args = parser.parse_args()

    if args.constants == "inline":
        mult, add = "0.5", "0.5"
    else:
        mult, add = "0.999", "0.001"

    grid = parse_grid(args.grid, args.iterations)
    tmpdir = tempfile.mkdtemp(prefix="fp16-tune-")

    variants = []
    for acc, unroll, local in grid:
        name = f"a{acc}_u{unroll}_l{local}"
        spv = build(tmpdir, name, make_shader(acc, unroll, local, mult, add))
        variants.append((name, spv, acc, local))

    print(f"GPU {args.gpu}: {len(variants)} variants, {args.rounds} rounds, "
          f"{args.repeats} repeats, SPIR-V in {tmpdir}")

    best = {name: 0.0 for name, *_ in variants}
    medians = {name: [] for name, *_ in variants}
    rng = random.Random(1234)
    for rnd in range(args.rounds):
        order = variants[:]
        rng.shuffle(order)
        for name, spv, acc, local in order:
            values, error = run_one(args, spv, acc, local)
            if values is None:
                print(f"  {name}: ERROR {error}")
                continue
            best[name] = max(best[name], values[0])
            medians[name].append(values[1])
        print(f"  round {rnd + 1}/{args.rounds} done")

    print("\n=== ranked by best TFLOPS ===")
    for name, *_ in sorted(variants, key=lambda v: -best[v[0]]):
        values = sorted(medians[name])
        median = values[len(values) // 2] if values else 0.0
        print(f"{name:16s} best {best[name]:7.3f}   median {median:7.3f}")


if __name__ == "__main__":
    main()
