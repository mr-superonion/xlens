#!/usr/bin/env python3
"""Shared configuration for sim.py and process.py:

- SkyMap constants and constructor (single-tract DiscreteSkyMap).
- Root output directory and per-config outdir builder.
- Filename conventions for truth, per-band exposure, and matched
  catalog products.

Keeping these in one place guarantees sim.py and process.py always
agree on where files live and how they are named.
"""
import os

from lsst.skymap.discreteSkyMap import DiscreteSkyMap, DiscreteSkyMapConfig

# ------------------------------
# SkyMap constants
# ------------------------------
TRACT_ID = 0
PATCH_ID = 0
PIXEL_SCALE = 0.2  # arcsec/pixel

# ------------------------------
# Input galaxy catalog
# ------------------------------
# Shared by the truth-catalog task and the image simulation task: the
# truth catalog carries the input-catalog property columns, so the two
# must always agree.
GALAXY_TYPE = "flagship2025"
# Selects which {survey}_{band} photometry columns are read from the
# input catalog; must cover the survey the image stage renders.
SURVEY_NAME_LIST = ["lsst"]
# Band whose truth magnitude matchPipe cuts on (mag_max_truth).
MATCH_BAND = "i"
# Faint limit of the truth catalog entering the match.  Note flagship's
# median lsst_i is 26.56, so 28.0 keeps ~94% of the truth galaxies;
# lower it (e.g. 27.0) if the cut should actually suppress faint truth
# rows competing for matches.
MAG_MAX_TRUTH = 28.0

# ------------------------------
# Output directory
# ------------------------------
# The flagship2025 set.  The earlier tree (seeds 0-39999 with the noise drawn
# in the simulation, Aug-Oct 2026) was renamed basic_shear_test_flagship2025_backup
# on 2026-10-13; this one holds NOISELESS images (sim.py --no-image-noise), the
# noise being added at processing time (process.py --add-noise).
OUTPUT_ROOT = (
    "/gpfs/mnt/gpfs02/astro/astro_desc/data/simulation/image_simulation/"
    "basic_shear_test_flagship2025"
)


def build_skymap():
    """Construct the single-tract DiscreteSkyMap shared by sim/process."""
    config = DiscreteSkyMapConfig()
    config.raList = [0.0]
    config.decList = [0.0]
    config.radiusList = [0.1]
    config.rotation = 0.0
    config.projection = "TAN"
    config.patchInnerDimensions = [1500, 1500]
    config.patchBorder = 0
    config.pixelScale = PIXEL_SCALE
    config.tractOverlap = 0.0
    return DiscreteSkyMap(config)


def _outdir(layout, test_target, shear_value, shear_mode, kind, version=None,
            tag=None):
    """Internal: build/create the output directory for `kind` in
    {'sim', 'process'}. sim.py writes truth + exposures to the 'sim'
    directory; process.py reads from 'sim' and writes catalogs to
    'process'.

    Two independent leaf-name suffixes let parallel processing runs
    coexist: `version` appends `-v<version>` (a throwaway integer tag for
    a re-run), `tag` appends `_<tag>` (a name for a configuration worth
    keeping, e.g. tag="spectral" -> `process_mode40_spectral/`).
    """
    subdir = f"{kind}_mode{shear_mode}"
    if version is not None:
        subdir = f"{subdir}-v{int(version)}"
    if tag:
        subdir = f"{subdir}_{tag}"
    outdir = os.path.join(
        OUTPUT_ROOT,
        f"constant_shear_{layout}",
        test_target,
        f"shear{int(shear_value * 100):02d}",
        subdir,
    )
    os.makedirs(outdir, exist_ok=True)
    return outdir


def sim_outdir(layout, test_target, shear_value, shear_mode, tag=None):
    """Directory that holds sim.py products (truth + per-band exposures).

    `tag` names a variant, e.g. tag="noiseless" -> ``sim_mode<N>_noiseless/``.
    """
    return _outdir(layout, test_target, shear_value, shear_mode, "sim", tag=tag)


def process_outdir(layout, test_target, shear_value, shear_mode, version=None,
                   tag=None):
    """Directory that holds process.py products (matched catalogs).

    `version` is an optional integer tag and `tag` an optional name; when
    set, outputs go to ``process_mode<N>-v<version>_<tag>/`` instead of
    ``process_mode<N>/``.
    """
    return _outdir(
        layout, test_target, shear_value, shear_mode, "process",
        version=version, tag=tag,
    )


# ------------------------------
# Seed grouping
# ------------------------------
# Seed-indexed products (truth catalogs, exposures, matched catalogs) are
# bucketed into group subdirectories of SEEDS_PER_GROUP seeds each, so no
# single directory holds more than ~10k entries: the 100000-seed campaign
# becomes group00/ .. group09/, with seed s in group{s // SEEDS_PER_GROUP}.
#
# Flat directories of 100k-400k files make `ls` unusable (glob expansion
# blows the argument limit) and make GPFS directory scans slow; the group
# layer costs one extra path component and nothing else.
#
# Set SEEDS_PER_GROUP = 0 for the old flat layout.  Summary partials are
# NOT seed-indexed and stay flat regardless.
SEEDS_PER_GROUP = 10000

# Group names are zero-padded to 2 digits, which covers up to 1e6 seeds at
# the current group size without a rename.
_GROUP_FMT = "group%02d"


def group_name(seed):
    """Name of the group subdirectory holding `seed`.

    >>> group_name(0), group_name(9999), group_name(10000), group_name(99999)
    ('group00', 'group00', 'group01', 'group09')
    """
    return _GROUP_FMT % (int(seed) // SEEDS_PER_GROUP)


def seed_dir(outdir, seed, make=False):
    """Directory inside `outdir` holding the products for `seed`.

    `make=True` creates it; readers leave it False so that a missing file
    fails loudly instead of silently creating empty group directories.
    """
    if not SEEDS_PER_GROUP:
        return outdir
    path = os.path.join(outdir, group_name(seed))
    if make:
        os.makedirs(path, exist_ok=True)
    return path


# ------------------------------
# Filename conventions
# ------------------------------
# All three take `make`, which writers set to True so the group directory
# exists before the file is opened.  Readers use the default.
def truth_path(outdir, seed, make=False):
    """Truth catalog for a given seed."""
    return os.path.join(seed_dir(outdir, seed, make), "truth-%05d.fits" % seed)


def exp_path(outdir, band, seed, make=False):
    """Simulated exposure for a given (band, seed)."""
    return os.path.join(seed_dir(outdir, seed, make),
                        "exp-%s-%05d.fits" % (band, seed))


def cat_path(outdir, seed, make=False):
    """Final matched catalog for a given seed."""
    return os.path.join(seed_dir(outdir, seed, make), "cat-%05d.fits" % seed)
