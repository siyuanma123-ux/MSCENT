#!/usr/bin/env python3
"""Verify trained-weight integrity against the committed SHA-256 fingerprints.

This script recomputes the SHA-256 of each checkpoint you have been granted and
compares it against ``checkpoints/CHECKSUMS.sha256`` (equivalently
``checkpoints/weights_manifest.json``). It is the single source of truth for
confirming that a given ``.pt`` file is exactly the checkpoint used to produce
the results in the manuscript.

Usage
-----
    # Verify every file listed in the manifest, resolved inside a directory:
    python scripts/verify_weights.py --weights-dir /path/to/granted/weights

    # Verify one explicit file against its logical name:
    python scripts/verify_weights.py \
        --file /path/mscnet_taskA_T2+ADC-to-DWI_best.pt \
        --name mscnet_taskA_T2+ADC-to-DWI_best.pt

Exit code is non-zero if any file is missing or fails verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "checkpoints" / "weights_manifest.json"
_CHUNK = 1 << 20  # 1 MiB


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST.exists():
        sys.exit(f"[FATAL] manifest not found: {MANIFEST}")
    with open(MANIFEST, "r", encoding="utf-8") as fh:
        return json.load(fh)


def verify_one(path: Path, expected: str, size: int | None = None) -> bool:
    if not path.exists():
        print(f"[MISSING] {path}")
        return False
    if size is not None and path.stat().st_size != size:
        print(f"[SIZE!=]  {path.name}: {path.stat().st_size} bytes, "
              f"expected {size}")
        # continue to hash anyway for a definitive answer
    actual = sha256_of(path)
    ok = actual.lower() == expected.lower()
    tag = "[  OK  ]" if ok else "[ FAIL ]"
    print(f"{tag}  {path.name}")
    if not ok:
        print(f"          expected {expected}")
        print(f"          actual   {actual}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", type=str, default=None,
                    help="Directory containing the granted checkpoints "
                         "(resolved by logical_name from the manifest).")
    ap.add_argument("--file", type=str, default=None,
                    help="Explicit path to a single checkpoint to verify.")
    ap.add_argument("--name", type=str, default=None,
                    help="logical_name in the manifest for --file.")
    args = ap.parse_args()

    manifest = load_manifest()
    entries = {c["logical_name"]: c for c in manifest["checkpoints"]}

    print(f"MSCNet weight verification — manifest {MANIFEST.name}")
    print(f"model={manifest['model']} arch={manifest['architecture']} "
          f"algo={manifest['hash_algorithm']}\n")

    results: list[bool] = []

    if args.file:
        if not args.name or args.name not in entries:
            sys.exit("[FATAL] --file requires a --name present in the manifest.")
        e = entries[args.name]
        results.append(verify_one(Path(args.file), e["sha256"], e.get("size_bytes")))
    elif args.weights_dir:
        wd = Path(args.weights_dir)
        for name, e in entries.items():
            results.append(verify_one(wd / name, e["sha256"], e.get("size_bytes")))
    else:
        ap.error("provide either --weights-dir or (--file and --name)")

    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} checkpoint(s) verified.")
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    main()
