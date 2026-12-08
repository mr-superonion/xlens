"""Detections duplicated across cell and patch boundaries are dropped.

Two neighbouring cells (or patches) can each keep the same source, one
pixel apart on either side of the shared inner boundary.  The pair is
removed after the cells / patches are put together: in the per-patch
row cut of the measurement tasks and again in MergePipe.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table
from lsst.pex.config import FieldValidationError

from xlens.processor.measure_base import (
    AnacalMeasureConfigBase,
    AnacalMeasureTaskBase,
)
from xlens.processor.merge import MergePipe, MergePipeConfig
from xlens.utils.catalog.duplicates import (
    MAX_DUPLICATE_RADIUS_PIX,
    duplicate_detection_mask,
)

SCALE = 0.168  # arcsec / pixel; x1_det and x2_det are pixels * SCALE

# pixel positions: an x-boundary pair, a y-boundary pair, a diagonal
# pair, the four copies of a cell corner, and three isolated sources
# (the last one 5 pixels from another: the closest one cell allows)
PIX = np.array(
    [
        (144, 500), (145, 500),            # 0, 1
        (800, 314), (800, 315),            # 2, 3
        (1164, 900), (1165, 901),          # 4, 5
        (484, 484), (485, 484), (484, 485), (485, 485),   # 6..9
        (2000, 2000), (2005, 2000), (3000, 100),          # 10..12
    ],
    dtype=float,
)
# the smallest (y, x) of every group survives
DROPPED = {1, 3, 5, 7, 8, 9}


def test_groups_keep_the_smallest_position():
    drop = duplicate_detection_mask(PIX[:, 0], PIX[:, 1], 2.0)
    assert set(np.flatnonzero(drop)) == DROPPED


def test_result_does_not_depend_on_row_order():
    rng = np.random.default_rng(3)
    for _ in range(5):
        perm = rng.permutation(len(PIX))
        drop = duplicate_detection_mask(PIX[perm, 0], PIX[perm, 1], 2.0)
        assert set(perm[drop]) == DROPPED


def test_radius_zero_and_small_inputs_flag_nothing():
    assert not duplicate_detection_mask(PIX[:, 0], PIX[:, 1], 0.0).any()
    assert not duplicate_detection_mask(PIX[:1, 0], PIX[:1, 1], 2.0).any()
    assert duplicate_detection_mask(PIX[:0, 0], PIX[:0, 1], 2.0).shape == (0,)


def test_rows_outside_the_candidates_are_ignored():
    # row 0 is about to be dropped for another reason: its partner must
    # then stay, or the source would lose both copies
    cand = np.ones(len(PIX), dtype=bool)
    cand[0] = False
    drop = duplicate_detection_mask(PIX[:, 0], PIX[:, 1], 2.0, candidates=cand)
    assert set(np.flatnonzero(drop)) == DROPPED - {1}


# --- the per-patch row cut of the measurement tasks --------------------------
def _catalog():
    n = len(PIX)
    cat = np.zeros(
        n,
        dtype=[("x1_det", "f8"), ("x2_det", "f8"), ("n_mask_base", "f4"),
               ("wsel", "f8"), ("is_primary", "?"), ("object_id", "i8")],
    )
    cat["x1_det"], cat["x2_det"] = PIX[:, 0] * SCALE, PIX[:, 1] * SCALE
    cat["wsel"] = 1.0
    cat["is_primary"] = True
    cat["object_id"] = 1000 + np.arange(n)
    return cat


def _select(cat, pixel_scale=SCALE, radius=2.0):
    stub = SimpleNamespace(
        config=SimpleNamespace(n_mask_base_max=1.0, duplicate_radius_pix=radius),
        log=logging.getLogger("test_duplicate_detections"),
    )
    return AnacalMeasureTaskBase._select_rows(stub, cat, pixel_scale=pixel_scale)


def test_row_cut_drops_duplicates_and_keeps_object_ids():
    out = _select(_catalog())
    kept = sorted(set(range(len(PIX))) - DROPPED)
    np.testing.assert_array_equal(out["object_id"], 1000 + np.array(kept))


def test_row_cut_is_skipped_without_pixel_scale_or_radius():
    # external detection catalogs pass no pixel scale; 0 disables the cut
    assert len(_select(_catalog(), pixel_scale=None)) == len(PIX)
    assert len(_select(_catalog(), radius=0.0)) == len(PIX)


def test_row_cut_keeps_the_copy_whose_partner_is_cut():
    cat = _catalog()
    cat["wsel"][0] = 0.0          # the copy that would have been kept
    cat["n_mask_base"][2] = 1.0   # same, for the second pair
    ids = set(_select(cat)["object_id"] - 1000)
    assert {1, 3} <= ids and not {0, 2} & ids


def test_config_default_and_range():
    cfg = AnacalMeasureConfigBase()
    cfg.fpfs.sigma_shapelets1 = 0.52
    assert cfg.duplicate_radius_pix == 2.0
    cfg.validate()
    cfg.duplicate_radius_pix = 0.0
    cfg.validate()
    for bad in (-1.0, MAX_DUPLICATE_RADIUS_PIX, 8.0):
        cfg.duplicate_radius_pix = bad
        with pytest.raises(FieldValidationError, match="duplicate_radius_pix"):
            cfg.validate()


# --- MergePipe ---------------------------------------------------------------
class _SkyMap(dict):
    """skymap[tract].getWcs().getPixelScale().asArcseconds() -> SCALE."""

    def __missing__(self, tract):
        scale = SimpleNamespace(asArcseconds=lambda: SCALE)
        wcs = SimpleNamespace(getPixelScale=lambda: scale)
        return SimpleNamespace(getWcs=lambda: wcs)


def _merge_pipe(**kw):
    cfg = MergePipeConfig()
    cfg.do_flexzboost = False
    for k, v in kw.items():
        setattr(cfg, k, v)
    return MergePipe(config=cfg)


def _table():
    t = Table(_catalog())
    # the two copies of a pair come from neighbouring patches
    t["patch_x"] = np.where(np.isin(np.arange(len(t)), [1, 3, 5]), 1, 0).astype(np.int32)
    return t


def test_merge_flags_duplicates_through_is_primary():
    t = _table()
    n = _merge_pipe()._flag_duplicates(t, _SkyMap(), 9813)
    assert n == len(DROPPED)
    assert set(np.flatnonzero(~np.asarray(t["is_primary"]))) == DROPPED


def test_merge_respects_rows_already_cut_and_the_off_switch():
    t = _table()
    t["wsel"][0] = 0.0
    _merge_pipe()._flag_duplicates(t, _SkyMap(), 9813)
    assert bool(t["is_primary"][1])
    t = _table()
    assert _merge_pipe(duplicate_radius_pix=0.0)._flag_duplicates(t, _SkyMap(), 9813) == 0
    assert np.asarray(t["is_primary"]).all()


def test_merge_config_range():
    cfg = MergePipeConfig()
    assert cfg.duplicate_radius_pix == 2.0
    cfg.duplicate_radius_pix = MAX_DUPLICATE_RADIUS_PIX
    with pytest.raises(ValueError, match="duplicate_radius_pix"):
        cfg.validate()
