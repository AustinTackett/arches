"""Run one TRaX cache experiment on Arches and/or CUDA from the repository root."""
import argparse
import csv
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sector_hit_rate.pct"]


def run(command, log=None):
    command = [str(arg) for arg in command]
    print("\n> " + subprocess.list2cmdline(command), flush=True)
    if log is None:
        subprocess.run(command, cwd=ROOT, check=True)
        return
    
    # Save the simulator's existing detailed output; echo the small final report.
    started = time.perf_counter()
    with log.open("w") as output:
        subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - started
    with log.open("a") as output:
        output.write(f"\nRunner wall time: {elapsed:.6f} s\n")
    text = log.read_text(errors="replace")
    start = text.find("\nCache benchmark:")
    end = text.find("Pixel mismatches:", start)
    if start == -1 or end == -1:
        raise RuntimeError(f"Missing benchmark summary: {log}")
    
    print(text[start:end] + text[end:].splitlines()[0])
    for line in text.splitlines():
        if line.startswith("Allocated pixel buffers:"):
            print(line)
    print(f"Full simulator log: {log}")


def print_gpu_metrics(path, pixels):
    # Nsight Compute raw CSV: header, units, then one row per profiled kernel.
    with path.open(newline="", errors="replace") as file:
        rows = list(csv.reader(file))
    
    header = next((i for i, row in enumerate(rows) if all(metric in row for metric in METRICS)), None)
    if header is None:
        raise RuntimeError(f"No kernel counters in {path}; check Nsight Compute output")
    
    columns = [rows[header].index(metric) for metric in METRICS]
    units, values = rows[header + 1:header + 3]

    if len(rows[header + 3:]) != 0:
        raise RuntimeError(f"Expected one kernel row: {path}")
    if any(units[column] not in ("byte", "bytes") for column in columns[:2]):
        raise RuntimeError(f"Expected base byte units: {path}")
    
    read, write, hit = [float(values[column].replace(",", "")) for column in columns]
    print("\nPhysical GPU hardware counters:")
    print(f"DRAM read bytes:  {read:,.0f} ({read/pixels:.3f} bytes/pixel)")
    print(f"DRAM write bytes: {write:,.0f} ({write/pixels:.3f} bytes/pixel)")
    print(f"L2 sector hit rate: {hit:.2f}%")
    print(f"Raw Nsight Compute counters: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, help="Square image width and height")
    parser.add_argument("mode", choices=["render", "denoise"])
    parser.add_argument("--backend", choices=["both", "gpu", "arches"], default="both")
    parser.add_argument("--sim", type=Path, default=ROOT / "build/src/arches-v2/Release/arches-v2.exe")
    parser.add_argument(
        "--gpu", type=Path,
        default=ROOT / "build/benchmarks/cache" / ("cache-cuda.exe" if os.name == "nt" else "cache-cuda"),
    )
    parser.add_argument("--l2-mib", type=int, help="Override simulated total L2 MiB")
    parser.add_argument("--tiles", type=int, help="Override simulated tile count")
    parser.add_argument(
        "--l2-lazy-fetch", type=int, choices=[0, 1],
        help="Arches L2 policy: 0 fetch-on-write, 1 lazy fetch; omitted uses preset",
    )
    parser.add_argument("--l2-dirty-threshold", type=int, choices=range(101), metavar="0..100")
    args = parser.parse_args()

    if (
        not 1 <= args.size <= 2048
        or (args.l2_mib is not None and args.l2_mib <= 0)
        or (args.tiles is not None and args.tiles <= 0)
    ):
        parser.error("Use a size in 1..2048 and positive cache capacity/tile count")

    pixels = args.size ** 2
    out = ROOT / "benchmarks/cache/results" / f"{args.size}-{args.mode}"
    
    if args.l2_lazy_fetch is not None:
        out = out / f"lazy{args.l2_lazy_fetch}"
    out = out / f"clean{args.l2_dirty_threshold if args.l2_dirty_threshold is not None else 'preset'}"
    if args.l2_mib is not None or args.tiles is not None:
        out = out / f"l2-{args.l2_mib or 'preset'}-tiles-{args.tiles or 'preset'}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.size} x {args.size} {args.mode}")
    
    l2_bytes = args.l2_mib * 1048576 if args.l2_mib is not None else None
    tiles = args.tiles
    
    if args.backend in ("gpu", "both"):
        device = subprocess.check_output([str(args.gpu.resolve()), "--device"], text=True)
        print(device.strip())
        match = re.search(r": (\d+) SMs, (\d+) bytes L2", device)
        if not match:
            raise RuntimeError("Cannot parse CUDA device information")
        if l2_bytes is None:
            l2_bytes = int(match[2])
        if tiles is None:
            tiles = int(match[1])
    
    if args.backend in ("gpu", "both"):
        # Separate unprofiled timing from the existing cold-cache counter collection.
        with (out / "gpu-timing.log").open("w") as timing:
            subprocess.run([str(args.gpu.resolve()), str(args.size), str(args.size), args.mode,
                            str(out / "gpu.png"), "--timing"], cwd=ROOT, stdout=timing,
                           stderr=subprocess.STDOUT, check=True)
        print((out / "gpu-timing.log").read_text())
        raw = out / "gpu.csv"
        raw.unlink(missing_ok=True)
        run([shutil.which("ncu") or "ncu", "--kernel-name", "regex:cache_benchmark", "--csv", "--page", "raw",
             "--cache-control", "all", "--print-units", "base", "--metrics", ",".join(METRICS),
             "--log-file", raw, args.gpu.resolve(), args.size, args.size,
             args.mode, out / "gpu.png"])
        print_gpu_metrics(raw, pixels)
    
    if args.backend in ("arches", "both"):
        run([args.sim.resolve(), f"--cache-benchmark={1 if args.mode == 'render' else 2}",
             f"--framebuffer-width={args.size}", f"--framebuffer-height={args.size}",
             *([f"--l2-total-bytes={l2_bytes}"] if l2_bytes is not None else []),
             *([f"--tile-count={tiles}"] if tiles is not None else []),
             *([f"--l2-lazy-fetch={args.l2_lazy_fetch}"] if args.l2_lazy_fetch is not None else []),
             *([f"--l2-dirty-threshold={args.l2_dirty_threshold}"] if args.l2_dirty_threshold is not None else []),
             "--logging-interval=100000"], out / "arches.log")
        (ROOT / "arches.png").replace(out / "arches.png")


if __name__ == "__main__":
    main()
