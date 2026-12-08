#!/usr/bin/env python3
"""Move flat seed-indexed products into group subdirectories, and back.

The campaign directories held one file per seed in a single flat directory
(100000 cat-*.fits, or 400000 exp/truth files).  At that size `ls` is
unusable -- shell glob expansion exceeds ARG_MAX -- and GPFS directory
scans are slow.  common.SEEDS_PER_GROUP buckets seeds into group00/ ..
group09/; this script migrates data already on disk to match.

Only files whose names carry a seed are touched:

    truth-<seed>.fits          cat-<seed>.fits          exp-<band>-<seed>.fits

The seed is read from the FILENAME, not from the directory listing order,
so the mapping is exact and the script is idempotent: files already inside
a correctly-named group directory are left alone, so an interrupted run can
simply be re-run.  Anything that does not match the three patterns is
reported and never moved -- summary partials (*.npz) are not seed-indexed
and must stay flat.

`--undo` reverses the migration (group dirs back to flat) using the same
filename-driven mapping, and removes the emptied group directories.

Renames are within one filesystem, so each is a cheap directory operation;
they are issued from a thread pool because the cost is syscall latency,
not CPU.

Usage
-----
  python regroup_seeds.py --dry-run                 # report, change nothing
  python regroup_seeds.py                           # migrate every seed dir
  python regroup_seeds.py --dirs <dir> [<dir> ...]  # just these
  python regroup_seeds.py --undo                    # flatten back
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Seed -> group mapping comes from common.py so the migration can never
# disagree with what sim.py/process.py will write afterwards.  Import the
# module without the LSST stack: common.py imports lsst.skymap at module
# level, which we do not need for the two pure helpers.
_COMMON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")
if not os.path.isfile(_COMMON):
    raise SystemExit(
        "no common.py beside %s -- run this through a campaign's scripts/\n"
        "symlink (basic_shear_test_flagship2025/scripts/regroup_seeds.py or\n"
        "cluster_shear_test_flagship2025/scripts/regroup_seeds.py), not the\n"
        "copy in xlens/bin/: the sibling common.py supplies SEEDS_PER_GROUP."
        % os.path.abspath(__file__))
_src = open(_COMMON, encoding="utf-8").read()
_ns = {"os": os}
# Anchor on the assignment at column 0, not the first textual occurrence:
# the word also appears in common.py's explanatory comment above it.
_at = re.search(r"^SEEDS_PER_GROUP\s*=", _src, re.M)
if _at is None:
    raise SystemExit("could not locate SEEDS_PER_GROUP in %s" % _COMMON)
exec(_src[_at.start():], _ns)                           # noqa: S102
SEEDS_PER_GROUP = _ns["SEEDS_PER_GROUP"]
group_name = _ns["group_name"]

# Both campaigns.  The basic tree has one exposure per (band, seed); the
# cluster tree adds a patch, "-p<patch>", to the exposure and catalog names.
# The seed is always the 5-digit field straight after the product name.
PATTERNS = (
    re.compile(r"^truth-(\d+)\.fits$"),
    re.compile(r"^cat-(\d+)\.fits$"),
    re.compile(r"^exp-[^-]+-(\d+)\.fits$"),
    re.compile(r"^cat-(\d+)-p\d+\.fits$"),
    re.compile(r"^exp-[^-]+-(\d+)-p\d+\.fits$"),
)
GROUP_RE = re.compile(r"^group\d+$")

# Leaf directories that hold seed-indexed products, in either campaign.
SEED_DIR_PREFIXES = ("sim_mode", "process_mode",
                     "sim_rot", "process_rot", "sim_truth_rot")

# This script lives in <campaign>/scripts/, so the campaign root is one level
# up -- which makes the same file correct in both the basic and the cluster
# tree, each picking up its own sibling common.py (and therefore its own
# SEEDS_PER_GROUP).
DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def seed_of(name):
    """Seed encoded in `name`, or None if it is not a seed-indexed product."""
    for rx in PATTERNS:
        m = rx.match(name)
        if m:
            return int(m.group(1))
    return None


def find_seed_dirs(root):
    """Every sim_mode*/process_mode* leaf under `root`."""
    out = []
    for dirpath, dirnames, _ in os.walk(root):
        base = os.path.basename(dirpath)
        if base == "summary" or base.startswith("summary-") \
                or GROUP_RE.match(base):
            dirnames[:] = []
            continue
        if base.startswith(SEED_DIR_PREFIXES):
            out.append(dirpath)
            dirnames[:] = [d for d in dirnames if not GROUP_RE.match(d)]
    return sorted(out)


def plan(target, undo):
    """(renames, skipped, unknown) for one directory.

    renames is a list of (src, dst) absolute paths.
    """
    renames, skipped, unknown = [], 0, []
    if undo:
        with os.scandir(target) as it:
            subs = [e.path for e in it if e.is_dir() and GROUP_RE.match(e.name)]
        for sub in subs:
            with os.scandir(sub) as it:
                for e in it:
                    if not e.is_file():
                        continue
                    if seed_of(e.name) is None:
                        unknown.append(e.path)
                        continue
                    renames.append((e.path, os.path.join(target, e.name)))
        return renames, skipped, unknown

    with os.scandir(target) as it:
        for e in it:
            if e.is_dir():
                continue
            seed = seed_of(e.name)
            if seed is None:
                unknown.append(e.path)
                continue
            dst = os.path.join(target, group_name(seed), e.name)
            if e.path == dst:
                skipped += 1
                continue
            renames.append((e.path, dst))
    return renames, skipped, unknown


def apply(renames, jobs):
    """Issue the renames; returns (done, errors)."""
    errors = []

    def one(pair):
        src, dst = pair
        try:
            os.rename(src, dst)
        except OSError as exc:
            errors.append((src, dst, str(exc)))

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(one, renames))
    return len(renames) - len(errors), errors


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--dirs", nargs="+", default=None,
                   help="explicit target directories (default: all under --root)")
    p.add_argument("--undo", action="store_true", help="flatten group dirs back")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args()

    targets = args.dirs if args.dirs else find_seed_dirs(args.root)
    if not targets:
        raise SystemExit("no sim_mode*/process_mode* directories found")

    verb = "flatten" if args.undo else "regroup"
    past = "flattened" if args.undo else "regrouped"
    print(f"{verb}: SEEDS_PER_GROUP={SEEDS_PER_GROUP}, "
          f"{len(targets)} directories, jobs={args.jobs}"
          f"{'  [DRY RUN]' if args.dry_run else ''}\n")

    t_all = time.time()
    tot_mv = tot_skip = tot_err = 0
    all_unknown = []
    for target in targets:
        renames, skipped, unknown = plan(target, args.undo)
        all_unknown += unknown
        tot_skip += skipped

        # Create the handful of group dirs once, not once per file.
        if renames and not args.undo and not args.dry_run:
            for d in sorted({os.path.dirname(dst) for _, dst in renames}):
                os.makedirs(d, exist_ok=True)

        if args.dry_run:
            ex = f"  e.g. {os.path.relpath(renames[0][0], target)} -> " \
                 f"{os.path.relpath(renames[0][1], target)}" if renames else ""
            print(f"  {os.path.basename(target):<48} "
                  f"move {len(renames):>7}  in-place {skipped:>7}{ex}")
            tot_mv += len(renames)
            continue

        t0 = time.time()
        done, errors = apply(renames, args.jobs)
        tot_mv += done
        tot_err += len(errors)
        dt = time.time() - t0
        rate = f"{done / dt:,.0f}/s" if dt > 0.01 and done else "-"
        print(f"  {os.path.basename(target):<48} "
              f"moved {done:>7}  in-place {skipped:>7}  {dt:6.1f}s  {rate:>10}")
        for src, dst, msg in errors[:3]:
            print(f"      ERROR {src} -> {dst}: {msg}")

        if args.undo:
            for sub in sorted(os.listdir(target)):
                sp = os.path.join(target, sub)
                if GROUP_RE.match(sub) and os.path.isdir(sp) and not os.listdir(sp):
                    os.rmdir(sp)

    print(f"\n{past} {tot_mv:,} files, {tot_skip:,} already in place, "
          f"{tot_err} errors, {time.time() - t_all:.1f}s")
    if all_unknown:
        print(f"\n{len(all_unknown)} file(s) NOT seed-indexed, left untouched:")
        for u in all_unknown[:10]:
            print("   ", u)
    if tot_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
