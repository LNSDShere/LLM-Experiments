"""Hardware detection (directive Part VII).

Reports CPU model, architecture, cores, caches, ISA flags, OS, memory, and
runtime versions. Portable: pure /proc parsing, no compilation, no assumed ISA.
Run:  python3 scripts/detect_hardware.py [--json out]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys


def read_cpuinfo():
    cpu = {"model": None, "flags": [], "cores": None, "arch": None, "cache_kb": None}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name") and cpu["model"] is None:
                    cpu["model"] = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and not cpu["flags"]:
                    cpu["flags"] = line.split(":", 1)[1].split()
                elif line.startswith("cache size") and cpu["cache_kb"] is None:
                    cpu["cache_kb"] = line.split(":", 1)[1].strip()
                elif line.startswith("processor") :
                    cpu["cores"] = (cpu["cores"] or 0) + 1
    except OSError:
        pass
    return cpu


def read_meminfo():
    mem = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, val = line.split(":", 1)
                mem[key.strip()] = val.strip()
    except OSError:
        pass
    return mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cpu = read_cpuinfo()
    mem = read_meminfo()
    flags = set(cpu["flags"])
    isa = {
        "x86-64_base(SSE2)": "lm" in flags and "sse2" in flags,
        "SSE3": "pni" in flags or "sse3" in flags,
        "SSSE3": "ssse3" in flags,
        "SSE4.1": "sse4_1" in flags,
        "SSE4.2": "sse4_2" in flags,
        "AVX": "avx" in flags,
        "AVX2": "avx2" in flags,
        "AVX512": any(f.startswith("avx512") for f in flags),
        "FMA": "fma" in flags,
        "NEON (ARM)": "neon" in flags or platform.machine().startswith("aarch"),
    }

    info = {
        "cpu_model": cpu["model"],
        "architecture": platform.machine(),
        "logical_cores": cpu["cores"] or os.cpu_count(),
        "cache_size_reported": cpu["cache_kb"],
        "isa_flags_present": sorted(f for f in flags if not f.startswith("avx512")),
        "isa_summary": isa,
        "os": f"{platform.system()} {platform.release()}",
        "mem_total": mem.get("MemTotal"),
        "mem_available": mem.get("MemAvailable"),
        "python": sys.version.split()[0],
        "numpy": __import__("numpy").__version__,
        "hostname": platform.node(),
    }
    print(json.dumps(info, indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(info, f, indent=1)
    # Target-hardware honesty banner
    print("\nNOTE: this report describes the machine it was run on. The owner's "
          "Pentium-class target laptop profile remains UNKNOWN until this script "
          "is run on that machine (HARDWARE_COMPATIBILITY.md).")


if __name__ == "__main__":
    main()
