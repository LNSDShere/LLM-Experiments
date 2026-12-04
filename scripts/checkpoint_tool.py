"""Checkpoint verification tool (directive Part XIV).

Verifies a directory against MANIFEST.sha256 (or builds the manifest), tests
ZIP integrity, and supports fresh-extraction verification.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import zipfile

EXCLUDE = {"MANIFEST.sha256", "CHECKPOINT_VERIFICATION.txt", "MANIFEST_META.json"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root):
    lines = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root)
            if rel in EXCLUDE or fn.endswith(".zip"):
                continue
            lines.append(f"{sha256(p)}  {rel}")
    return "\n".join(lines) + "\n"


def verify_manifest(root):
    mf = os.path.join(root, "MANIFEST.sha256")
    ok = missing = bad = 0
    with open(mf) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split("  ", 1)
            p = os.path.join(root, rel)
            if not os.path.exists(p):
                missing += 1
                print(f"  MISSING {rel}")
                continue
            if sha256(p) != expected:
                bad += 1
                print(f"  MISMATCH {rel}")
            else:
                ok += 1
    return ok, missing, bad


def verify_zip(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        names = z.namelist()
    return bad is None, len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["manifest", "verify", "zipcheck"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--zip", default=None)
    args = ap.parse_args()
    root = args.root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.command == "manifest":
        print(build_manifest(root), end="")
    elif args.command == "verify":
        ok, missing, bad = verify_manifest(root)
        print(f"manifest verify: {ok} OK, {missing} missing, {bad} mismatched")
        sys.exit(0 if (missing == 0 and bad == 0) else 1)
    elif args.command == "zipcheck":
        good, n = verify_zip(args.zip)
        print(f"zip {args.zip}: integrity={'OK' if good else 'CORRUPT'}, {n} entries")
        sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
