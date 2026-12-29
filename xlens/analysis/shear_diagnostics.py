# This file is part of xlens.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Per-tract shear-catalog diagnostics: mean shear binned by object /
PSF properties, and the standard sanity histograms.

:class:`ShearStatsPipe` consumes ONE tract's merged anacal catalog and
writes RAW SUMS, never ratios, exactly like the cluster lensing test:
per property bin it stores ``sum(w e1)``, ``sum(w e2)``, the two
component responses and ``n_gal``, so any collection of tracts can be
stacked by plain addition and the mean shear bootstrapped over tracts:

    <gamma_1>(bin) = sum_we1 / sum_r1,   <gamma_2>(bin) = sum_we2 / sum_r2

with the bin abscissa placed at the weighted mean property,
``sum_wx / sum_w``.  Everything (mean-shear bins and histograms) is
computed AFTER the basic source selection (``i_mag_fpfs1 < 25``,
``i_s2n_fpfs1 > 10``, ``|e| < 0.4``, ``n_mask_base < 0.035``,
``trace = (m00 + m20)/m00 > 0.1``, i-band ``PSF FWHM < 0.8``
arcsec by default --
the cluster-test cuts).

Shear convention (same as the cluster test): ``we_i = wsel * fpfs1_e_i``
and the per-object response ``r_i = wsel * de_i/dg_i + dwsel/dg_i * e_i``;
the cluster test's single ``sum_R`` is ``(sum_r1 + sum_r2) / 2``.

With ``shape_weight_params`` set, the optimal shape weight ``w_opt =
f1(fpfs1_s2n) f2(esq)`` (:mod:`xlens.utils.catalog.shape_weight`) is
applied first, ``e_i <- w_opt e_i`` with the chain-rule response, so the
sums above are of ``e_opt``.  ``catalog_shape_weight_params`` declares a
w_opt the merge already put in the shape columns (``MergePipe.
shape_weight_target = "shape"``).  ``hist_shape_weighted`` picks whether
the shape and response histograms show the w_opt-weighted or the
unweighted shape; w_opt is divided out for them when needed.

The binning definitions live in the module-level registries below
(:data:`PROPERTY_BINS`, :data:`HIST_BINS`, :data:`HIST2D_BINS`), plain
code rather than configuration: each entry is a numpy expression over
catalog columns plus its bin edges.  An entry whose columns are absent
from the catalog is skipped with a warning, not an error -- so the PSF
properties (from the ``{survey}_{band}_ext_shapeHSM_HsmPsfMoments_*``
columns written under ``doPsfHsmMoments``) activate automatically once
the measurement carries them.
"""

__all__ = [
    "ShearStatsPipeConfig",
    "ShearStatsPipe",
    "ShearStatsPipeConnections",
]

from typing import Any

import lsst.pipe.base.connectionTypes as cT
import numpy as np
from lsst.pex.config import DictField, Field, ListField
from lsst.pipe.base import (
    PipelineTask,
    PipelineTaskConfig,
    PipelineTaskConnections,
    Struct,
)
from numpy.typing import NDArray

from ..utils.catalog.shape_weight import (
    apply_optimal_shape_weight,
    parse_shape_weight_params,
    remove_optimal_shape_weight,
)

# ----------------------------------------------------------------------
# Binning registries.  Axis = (expr, lo, hi, nbins, log); ``expr`` is a
# numpy expression over catalog columns (``np.`` allowed).  Entries with
# missing columns are skipped at run time with a warning.
# ----------------------------------------------------------------------
_XX = "SURVEY_i_ext_shapeHSM_HsmPsfMoments_xx"
_YY = "SURVEY_i_ext_shapeHSM_HsmPsfMoments_yy"
_XY = "SURVEY_i_ext_shapeHSM_HsmPsfMoments_xy"

# Mean-shear null-test properties.
PROPERTY_BINS = {
    "i_mag": ("SURVEY_i_mag_fpfs1", 20.0, 25.0, 10, False),
    "gmr_color": ("SURVEY_g_mag_fpfs1 - SURVEY_r_mag_fpfs1", -0.5, 2.5, 12, False),
    "rmi_color": ("SURVEY_r_mag_fpfs1 - SURVEY_i_mag_fpfs1", -0.5, 2.0, 12, False),
    "imz_color": ("SURVEY_i_mag_fpfs1 - SURVEY_z_mag_fpfs1", -0.5, 1.5, 12, False),
    "zmy_color": ("SURVEY_z_mag_fpfs1 - SURVEY_y_mag_fpfs1", -0.5, 1.0, 12, False),
    "n_mask_base": ("n_mask_base", 0.0, 0.035, 10, False),
    # Local background under the source, from the detection image. The
    # coadd mask planes miss a coherent background offset -- scattered
    # light, or a sky-subtraction failure in one visit -- but this does
    # not: on such a region the median runs several times the
    # surrounding value, while n_mask_base stays exactly 0 and the
    # coverage cuts do nothing. Log-spaced, since the distribution
    # spans decades and is positive through the bulk.
    # Focused on the bulk: 88% of sources sit below bkg = 1, and
    # the low tail reaches -0.6 at p0.1 (the true minimum, -24, is
    # a lone outlier). Deliberately NOT percentile-trimmed -- see
    # the fixed-range list in compute_bin_ranges.py.
    "bkg": ("bkg", -0.6, 1.0, 5, False),
    "discontinuity": ("n_mask_discontinuity", 0.0, 1.0, 10, False),

    "g_flux_err": ("SURVEY_g_flux_fpfs1_err", 22.0, 32.0, 10, False),
    "r_flux_err": ("SURVEY_r_flux_fpfs1_err", 37.0, 52.0, 10, False),
    "i_flux_err": ("SURVEY_i_flux_fpfs1_err", 46.0, 82.0, 10, False),
    "z_flux_err": ("SURVEY_z_flux_fpfs1_err", 95.0, 130.0, 10, False),
    "y_flux_err": ("SURVEY_y_flux_fpfs1_err", 200.0, 275.0, 10, False),
    # The same flux errors averaged over sky pixels (a HEALPix map of the
    # per-pixel mean, attached to the catalog by the caller as the columns
    # map_<b>_flux_err). A cut on these follows the survey's depth pattern
    # without the object-to-object scatter that makes a per-object cut
    # ragged. Skipped, like any property, when the columns are absent.
    "g_flux_err_map": ("map_g_flux_err", 22.0, 32.0, 10, False),
    "r_flux_err_map": ("map_r_flux_err", 37.0, 52.0, 10, False),
    "i_flux_err_map": ("map_i_flux_err", 46.0, 82.0, 10, False),
    "z_flux_err_map": ("map_z_flux_err", 95.0, 130.0, 10, False),
    "y_flux_err_map": ("map_y_flux_err", 200.0, 275.0, 10, False),
    "g_mag": ("SURVEY_g_mag_fpfs1", 21.0, 27.0, 12, False),
    "r_mag": ("SURVEY_r_mag_fpfs1", 20.0, 25.5, 11, False),
    "z_mag": ("SURVEY_z_mag_fpfs1", 19.5, 25.0, 11, False),
    "y_mag": ("SURVEY_y_mag_fpfs1", 19.0, 25.5, 13, False),
    "trace": ("(fpfs1_m00 + fpfs1_m20) / fpfs1_m00", 0.1, 1.6, 12, False),
    "abs_e": ("np.sqrt(esq)", 0.0, 0.4, 10, False),
    # sky position: wide ranges covering all fields; bins outside the
    # footprint stay empty and are dropped by the plot's n_gal floor
    "ra": ("ra", 0.0, 360.0, 72, False),
    "dec": ("dec", -8.0, 46.0, 27, False),
}

# Per-band flux S/N (SURVEY_<b>_s2n_fpfs1). The selection cuts on the
# i-band S/N only, so the other bands still reach low values -- a shear
# trend against them is the test for noise-driven shape bias in the
# bands that were never cut on. Log-spaced like the i-band entry;
# ranges are superseded by --bin-trim when it is used.
_SNR_RANGE = {
    "g": (1.0, 100.0), "r": (1.0, 150.0), "i": (10.0, 320.0),
    "z": (1.0, 150.0), "y": (1.0, 100.0),
}
for _b in "grizy":
    _lo, _hi = _SNR_RANGE[_b]
    PROPERTY_BINS["%s_snr" % _b] = (
        "SURVEY_%s_s2n_fpfs1" % _b, _lo, _hi, 10, True,
    )

# Per-band coadd depth: the Gaussian-weighted mean of that band's
# nImage over the source footprint (SURVEY_<b>_n_inputs, written by the
# measurement when the visit-count maps are supplied). Ranges are the
# observed 1-99 percentiles over 24 tracts spanning all six fields;
# g,r are shallower than i,z,y, matching HSC's full-depth criterion of
# >= 4 visits in g,r and >= 6 in i,z,y. Sources with fewer inputs sit
# where the coadd's outlier rejection has least leverage, so a shear
# trend against this is the direct test for artefact contamination.
_N_INPUTS_RANGE = {
    "g": (2.0, 10.0), "r": (2.0, 7.0), "i": (3.0, 12.0),
    "z": (3.0, 10.0), "y": (3.0, 10.0),
}
for _b in "grizy":
    _lo, _hi = _N_INPUTS_RANGE[_b]
    PROPERTY_BINS["%s_n_inputs" % _b] = (
        "SURVEY_%s_n_inputs" % _b, _lo, _hi, int(_hi - _lo), False,
    )

# Per-band PSF properties from the HSM moment columns. FWHM [arcsec] =
# 2*sqrt(2 ln 2) * sigma [pixel] * the pixel scale; ranges from the
# observed
# 1-99 percentiles per band (i is tightened by the FWHM < 0.8 cut).
_PSF_FWHM_RANGE = {
    "g": (0.55, 1.15), "r": (0.45, 1.05), "i": (0.55, 0.8),
    "z": (0.45, 0.9), "y": (0.5, 0.9),
}
for _b in "grizy":
    _bxx = f"SURVEY_{_b}_ext_shapeHSM_HsmPsfMoments_xx"
    _byy = f"SURVEY_{_b}_ext_shapeHSM_HsmPsfMoments_yy"
    _bxy = f"SURVEY_{_b}_ext_shapeHSM_HsmPsfMoments_xy"
    PROPERTY_BINS[f"psf_e1_{_b}"] = (
        f"({_bxx} - {_byy}) / ({_bxx} + {_byy})", -0.1, 0.1, 12, False)
    PROPERTY_BINS[f"psf_e2_{_b}"] = (
        f"2.0 * {_bxy} / ({_bxx} + {_byy})", -0.1, 0.1, 12, False)
    _lo, _hi = _PSF_FWHM_RANGE[_b]
    PROPERTY_BINS[f"psf_fwhm_{_b}"] = (
        f"2.3548200 * np.sqrt(0.5 * ({_bxx} + {_byy}))",
        _lo, _hi, 12, False)
    # Spin-2 4th-order PSF ellipticity from the HSM standardized
    # higher-order moments (Zhang et al.): e4_1 = M40 - M04,
    # e4_2 = 2 (M31 + M13).
    _bh = f"SURVEY_{_b}_ext_shapeHSM_HigherOrderMomentsPSF_"
    PROPERTY_BINS[f"psf_e4_1_{_b}"] = (
        f"{_bh}40 - {_bh}04", -0.03, 0.03, 12, False)
    PROPERTY_BINS[f"psf_e4_2_{_b}"] = (
        f"2.0 * ({_bh}31 + {_bh}13)", -0.03, 0.03, 12, False)
    # 4th-order PSF size (radial kurtosis), M40 + M04 + 2 M22; 2 for a
    # Gaussian, larger for extended wings.
    PROPERTY_BINS[f"psf_m4_{_b}"] = (
        f"{_bh}40 + {_bh}04 + 2.0 * {_bh}22", 2.05, 2.35, 12, False)

# Shape response (de1/dg1 + de2/dg2)/2, without wsel. Whether the shape
# (and so this response) carries w_opt is set by hist_shape_weighted; the
# weighted response sum(wsel de/dg + dwsel/dg e) stays in the mean-shear
# sums. Shared by the 1-D histogram and the magnitude-response 2-D one.
_RESPONSE_EXPR = "0.5 * (fpfs1_de1_dg1 + fpfs1_de2_dg2)"

# FPFS resolution, (M00 + M20)/M00. The catalog carries no galaxy
# second moments, so this is the size-like quantity available: it is
# what the basic ``trace_min`` cut acts on, small for sources the PSF
# barely resolves and approaching 1 for well-resolved ones.
_RESOLUTION_EXPR = "(fpfs1_m00 + fpfs1_m20) / fpfs1_m00"

# 1-D sanity histograms. Ranges cover the observed p0.1-p99.9 over 8
# tracts spanning all six fields, so the tails are visible without the
# bulk being squeezed into two bins.
HIST_BINS = {
    "g_mag": ("SURVEY_g_mag_fpfs1", 18.0, 27.0, 90, False),
    "r_mag": ("SURVEY_r_mag_fpfs1", 18.0, 27.0, 90, False),
    "i_mag": ("SURVEY_i_mag_fpfs1", 18.0, 27.0, 90, False),
    "z_mag": ("SURVEY_z_mag_fpfs1", 18.0, 27.0, 90, False),
    "y_mag": ("SURVEY_y_mag_fpfs1", 18.0, 27.0, 90, False),
    "abs_e1": ("np.abs(fpfs1_e1)", 0.0, 0.6, 80, False),
    "abs_e2": ("np.abs(fpfs1_e2)", 0.0, 0.6, 80, False),
    "response": (_RESPONSE_EXPR, -1.0, 3.0, 80, False),
    "resolution": (_RESOLUTION_EXPR, 0.0, 1.6, 80, False),
}

# Per-band S/N, flux error and PSF FWHM. Only the i-band S/N is cut on
# (s2n > 10), so the others keep their full range; the three quantities
# span very different values band to band, which is why S/N and the
# flux error are log-spaced -- on a linear axis g would collapse onto
# the origin while y ran off the end.
#
# The flux-error and PSF-FWHM ranges span BOTH surveys, which is why
# they look loose for either one alone: HSC sits at sigma_f 15-330 nJy
# and FWHM 0.4-1.2", DP2 at 90-870 nJy and 0.9-1.46". Unlike the
# mean-shear axes, these are not overridden by bin_ranges_file -- the
# edges are baked into the stored counts, so changing them means
# rerunning the task.
for _b in "grizy":
    HIST_BINS["%s_snr" % _b] = (
        "SURVEY_%s_s2n_fpfs1" % _b, 1.0, 3000.0, 72, True,
    )
    HIST_BINS["%s_flux_err" % _b] = (
        "SURVEY_%s_flux_fpfs1_err" % _b, 15.0, 900.0, 80, True,
    )
    HIST_BINS["%s_flux_err_map" % _b] = (
        "map_%s_flux_err" % _b, 15.0, 900.0, 80, True,
    )
    _bxx = f"SURVEY_{_b}_ext_shapeHSM_HsmPsfMoments_xx"
    _byy = f"SURVEY_{_b}_ext_shapeHSM_HsmPsfMoments_yy"
    HIST_BINS["%s_psf_fwhm" % _b] = (
        f"2.3548200 * np.sqrt(0.5 * ({_bxx} + {_byy}))",
        0.40, 1.60, 80, False,
    )
    # Fine bins on purpose: n_inputs is a comb of integer spikes with a
    # continuum between them (sources straddling a coverage step), and
    # a per-visit binning hides that structure.
    HIST_BINS["%s_n_inputs" % _b] = (
        "SURVEY_%s_n_inputs" % _b, 0.0, 14.0, 70, False,
    )

# 2-D histograms: name -> (x axis, y axis). The four below mirror the
# corner plots of the S23B shape-catalog notebook (4_test_histogram):
# i magnitude against colour (twice), against the shear response, and
# against size. The x range stops at the i < 25 basic cut rather than
# the notebook's 26, since nothing survives above it.
HIST2D_BINS = {
    "cmd_i_rmi": (
        ("SURVEY_i_mag_fpfs1", 20.0, 25.0, 60, False),
        ("SURVEY_r_mag_fpfs1 - SURVEY_i_mag_fpfs1", -0.2, 1.3, 60, False),
    ),
    "cmd_i_imz": (
        ("SURVEY_i_mag_fpfs1", 20.0, 25.0, 60, False),
        ("SURVEY_i_mag_fpfs1 - SURVEY_z_mag_fpfs1", -0.5, 1.0, 60, False),
    ),
    "mag_response": (
        ("SURVEY_i_mag_fpfs1", 20.0, 25.0, 60, False),
        (_RESPONSE_EXPR, -0.5, 1.2, 60, False),
    ),
    "mag_resolution": (
        ("SURVEY_i_mag_fpfs1", 20.0, 25.0, 60, False),
        (_RESOLUTION_EXPR, 0.1, 1.5, 60, False),
    ),
}

# One row per (property, bin) of the mean-shear test.  All sums are over
# the selected sources in the bin; stacking tracts = adding rows with the
# same (property, bin).
MEANSHEAR_DTYPE = np.dtype([
    ("property", "U32"),
    ("bin", np.int32),
    ("x_min", np.float64),
    ("x_max", np.float64),
    ("n_gal", np.int64),
    ("sum_w", np.float64),
    ("sum_wx", np.float64),
    ("sum_we1", np.float64),
    ("sum_we2", np.float64),
    ("sum_r1", np.float64),
    ("sum_r2", np.float64),
])

# One row per (histogram, bin); 2-D histograms use (ix, iy) with the y
# edge columns filled, 1-D ones have iy = -1 and NaN y edges.
HIST_DTYPE = np.dtype([
    ("name", "U32"),
    ("ix", np.int32),
    ("iy", np.int32),
    ("x_min", np.float64),
    ("x_max", np.float64),
    ("y_min", np.float64),
    ("y_max", np.float64),
    ("count", np.int64),
])


def _axis_edges(axis, span=None) -> tuple[str, NDArray]:
    """Registry axis tuple -> (expr, bin edges).

    ``span`` replaces the registry's hand-picked ``(lo, hi)`` with a
    data-derived pair -- the ``[trim, 100-trim]`` percentiles from
    :func:`percentile_span`.  The bin COUNT and spacing are unchanged:
    the bins stay uniform (or log), only the range moves, so the
    figures keep evenly spaced bins rather than equal-count ones.
    """
    expr, lo, hi, nbins, log = axis
    if span is not None:
        lo, hi = float(span[0]), float(span[1])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return expr, np.array([], dtype=np.float64)
    if log and lo > 0:
        return expr, np.geomspace(lo, hi, nbins + 1)
    # A percentile-trimmed range can reach <= 0 on a quantity that is
    # mostly positive (bkg goes slightly negative where the sky is
    # over-subtracted). Fall back to linear rather than failing.
    if log:
        return expr, np.linspace(lo, hi, nbins + 1)
    return expr, np.linspace(lo, hi, nbins + 1)


def percentile_span(values: NDArray, trim: float) -> tuple[float, float]:
    """``(lo, hi)`` at the ``[trim, 100-trim]`` percentiles.

    The registry's fixed ranges were hand-picked and are stale as soon
    as the selection changes: bins fall outside the data (empty, then
    dropped by the plot) or clip a real tail. Trimming by percentile
    puts the axis where the sources actually are.  ``trim`` is in
    PERCENT, so 2.0 means 2%-98%.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.nan, np.nan)
    lo, hi = np.percentile(v, [trim, 100.0 - trim])
    return (float(lo), float(hi))


def _eval_columns(catalog: NDArray, expr: str) -> NDArray:
    """Evaluate a column expression (``np.`` allowed) on the catalog.

    Raises KeyError naming the first missing column, so callers can skip
    an entry whose inputs this catalog does not carry.
    """
    namespace = {}
    for name in catalog.dtype.names:
        if name in expr:
            namespace[name] = np.asarray(catalog[name], dtype=np.float64)
    try:
        return np.asarray(
            eval(expr, {"__builtins__": {}, "np": np}, namespace),
            dtype=np.float64,
        )
    except NameError as err:
        raise KeyError(str(err)) from err


class ShearStatsPipeConnections(
    PipelineTaskConnections,
    dimensions=("skymap", "tract"),
    defaultTemplates={"inputName": "deep_coadd"},
):
    mergedCatalog = cT.Input(
        doc="Tract-level merged anacal catalog from MergePipe.",
        name="{inputName}_anacal_merged",
        storageClass="ArrowAstropy",
        dimensions=("skymap", "tract"),
    )
    meanShearStats = cT.Output(
        doc=(
            "Mean-shear null-test sums: one row per (property, bin) "
            "with n_gal, sum_w, sum_wx, sum_we1, sum_we2, sum_r1, "
            "sum_r2 over the selected sources. Raw sums so tracts "
            "stack by addition; <gamma_i> = sum_we_i / sum_r_i and "
            "the bin abscissa is <x> = sum_wx / sum_w."
        ),
        name="{inputName}_anacal_meanshear_stats",
        storageClass="ArrowAstropy",
        dimensions=("skymap", "tract"),
    )
    histStats = cT.Output(
        doc=(
            "Histogram counts after the basic selection: one row per "
            "(histogram, bin); 2-D histograms use (ix, iy) with y "
            "edges, 1-D ones have iy = -1."
        ),
        name="{inputName}_anacal_hist_stats",
        storageClass="ArrowAstropy",
        dimensions=("skymap", "tract"),
    )


class ShearStatsPipeConfig(
    PipelineTaskConfig,
    pipelineConnections=ShearStatsPipeConnections,
):
    survey = Field[str](
        doc=(
            "Column-name prefix of the per-band measurements: 'hsc' "
            "reads hsc_i_mag_fpfs1, 'lsst' reads lsst_i_mag_fpfs1. "
            "The binning registries are written against a SURVEY_ "
            "placeholder that this replaces, so one set of definitions "
            "serves every survey."
        ),
        default="hsc",
    )
    mag_max = Field[float](
        doc="Basic selection: keep {survey}_i_mag_{mag_kind} < mag_max (finite).",
        default=25.0,
    )
    mag_kind = Field[str](
        doc=(
            "Which magnitude every magnitude cut, colour cut and magnitude / "
            "colour binning reads: ``{survey}_{band}_mag_{mag_kind}``. "
            "'fpfs1' (default) is the FPFS shapelet flux; 'gauss1' / "
            "'gauss2' are the fixed-aperture Gaussian fluxes -- the ones to "
            "use when the FPFS kernel follows the PSF, since then the fpfs1 "
            "magnitude is not a fixed-aperture magnitude."
        ),
        default="fpfs1",
    )
    deredden = Field[bool](
        doc=(
            "If True subtract the Galactic extinction a_{survey}_{band} "
            "(written by photoZPipe with do_dust_correction and carried by "
            "the merge) from every {survey}_{band}_mag_* column before the "
            "selection and binning, so magnitude / colour cuts and bins use "
            "dereddened magnitudes. Raises if an a_ column is missing for a "
            "band that has magnitude columns."
        ),
        default=False,
    )
    flux_err_kind = Field[str](
        doc=(
            "Which flux error the flux-error cuts and bins read: "
            "``{survey}_{band}_flux_{flux_err_kind}_err``. 'fpfs1' "
            "(default), or 'gauss1' / 'gauss2' for the fixed-aperture "
            "Gaussian flux errors (a depth / seeing measure that does not "
            "move with a PSF-following FPFS kernel)."
        ),
        default="fpfs1",
    )
    snr_column = Field[str](
        doc=(
            "Column the S/N cut reads. Empty (default) means the i-band "
            "``{survey}_i_s2n_fpfs1``; ``fpfs1_s2n`` selects on the "
            "band-combined S/N MergePipe writes with the shape's weights."
        ),
        default="",
    )
    snr_min = Field[float](
        doc="Basic selection: keep {survey}_i_s2n_fpfs1 > snr_min.",
        default=10.0,
    )
    snr_max = Field[float](
        doc=(
            "Basic selection: keep {snr_max_column} < snr_max, an upper S/N "
            "limit against stars, bright galaxies and blends at very high "
            "S/N. 0 (default) means no upper limit."
        ),
        default=0.0,
    )
    snr_max_column = Field[str](
        doc="Column the snr_max cut reads (default: the band-combined S/N).",
        default="fpfs1_s2n",
    )
    esq_max = Field[float](
        doc="Basic selection: keep esq = |e|^2 < esq_max (|e| < 0.4).",
        default=0.16,
    )
    n_mask_base_max = Field[float](
        doc=(
            "Basic selection: keep n_mask_base < n_mask_base_max, where "
            "n_mask_base is the Gaussian-weighted masked FRACTION in "
            "[0, 1]."
        ),
        default=0.035,
    )
    trace_min = Field[float](
        doc=(
            "Basic selection: keep trace = (fpfs1_m00 + fpfs1_m20) / "
            "fpfs1_m00 > trace_min (removes poorly resolved sources)."
        ),
        default=0.1,
    )
    mag_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band upper limit on {survey}_{band}_mag_fpfs1, e.g. "
            "{'g': 28.0, 'r': 27.0}. Empty means no per-band cut.\n\n"
            "This is a SANITY cut, not a depth cut: flux_to_mag "
            "saturates at 40 for a non-detection or negative flux, and "
            "those sentinels reach the 99.9th percentile in g and y. "
            "Left in, they land in the extreme colour bins and dominate "
            "them. The i band is already covered by mag_max."
        ),
    )
    snr_min_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band LOWER limit on {survey}_{band}_s2n_fpfs1, e.g. "
            "{'r': 6.0}, applied in addition to snr_min. Empty means no "
            "per-band S/N cut."
        ),
    )
    flux_err_min_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band LOWER limit on {survey}_{band}_flux_fpfs1_err, "
            "e.g. {'g': 25.0}. Empty means no lower limit.\n\n"
            "flux_fpfs1_err is a fixed-aperture flux error, so it is "
            "set by the cell's noise and PSF rather than by the source "
            "-- within a patch it varies by only a few percent, while "
            "across the survey it spans a factor of two. Cutting on it "
            "therefore selects on DEPTH and seeing, not on the galaxy."
        ),
    )
    flux_err_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band UPPER limit on {survey}_{band}_flux_fpfs1_err. "
            "See flux_err_min_bands."
        ),
    )
    psf_fwhm_min_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band LOWER limit on the PSF FWHM [arcsec], e.g. "
            "{'r': 0.48, 'i': 0.48}. Empty means no lower limit. The "
            "FWHM comes from the ext_shapeHSM PSF moments of that band; "
            "a band whose columns are absent is skipped with a warning "
            "rather than dropping every source."
        ),
    )
    psf_fwhm_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band UPPER limit on the PSF FWHM [arcsec], e.g. "
            "{'r': 1.1, 'i': 0.8, 'z': 1.1}. Empty means no upper "
            "limit. Independent of the single-band psf_fwhm_max, which "
            "cuts only on i -- set that to 0 when using this."
        ),
    )
    color_abs_max = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Upper limit on |m_b1 - m_b2|, keyed 'b1-b2', e.g. "
            "{'r-i': 1.3, 'i-z': 1.0}. Empty disables the cut.\n\n"
            "A colour cut is a crude but effective junk filter: "
            "flux_to_mag saturates at 40 for a non-detection or a "
            "negative flux, so a blended or badly deblended source "
            "lands at an extreme colour rather than a plausible one. "
            "Absolute value on purpose -- a wildly NEGATIVE colour is "
            "as unphysical as a wildly positive one."
        ),
    )
    psf_e1_abs_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band upper limit on |PSF e1| = |(xx - yy)/(xx + yy)| "
            "from the ext_shapeHSM PSF moments, e.g. "
            "{'r': 0.06, 'i': 0.06, 'z': 0.06}. Empty disables it; a "
            "band whose columns are absent is skipped with a warning "
            "rather than emptying the selection.\n\n"
            "This removes the extreme-ellipticity tail of the PSF, "
            "where the model is least trustworthy and any leakage into "
            "the galaxy shape is largest."
        ),
    )
    psf_e2_abs_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band upper limit on |PSF e2| = |2 xy/(xx + yy)|. "
            "See psf_e1_abs_max_bands."
        ),
    )
    psf_m4_min_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band LOWER limit on the 4th-order PSF size "
            "M40 + M04 + 2 M22 from the ext_shapeHSM higher-order PSF "
            "moments (2 for a Gaussian), e.g. {'i': 2.14}. Empty disables "
            "it; a band whose columns are absent is skipped with a warning."
        ),
    )
    psf_m4_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band UPPER limit on the 4th-order PSF size "
            "M40 + M04 + 2 M22. See psf_m4_min_bands."
        ),
    )
    psf_e4_1_min_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band LOWER limit on the 4th-order PSF ellipticity "
            "e4_1 = M40 - M04 (ext_shapeHSM higher-order PSF moments), "
            "e.g. {'r': -0.013}. Empty disables it; a band whose columns "
            "are absent is skipped with a warning."
        ),
    )
    psf_e4_1_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc="Per-band UPPER limit on e4_1 = M40 - M04. See psf_e4_1_min_bands.",
    )
    psf_e4_2_min_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band LOWER limit on the 4th-order PSF ellipticity "
            "e4_2 = 2 (M31 + M13); see psf_e4_1_min_bands."
        ),
    )
    psf_e4_2_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc="Per-band UPPER limit on e4_2 = 2 (M31 + M13). See psf_e4_2_min_bands.",
    )
    n_inputs_max_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band CEILING on {survey}_{band}_n_inputs, e.g. {'i': 10}: "
            "a source is kept when every listed band is STRICTLY BELOW its "
            "threshold (removes over-deep overlap regions). Same integer-"
            "comb caveat as n_inputs_min_bands. Empty disables the cut."
        ),
    )
    n_inputs_min_bands = DictField(
        keytype=str, itemtype=float, default={},
        doc=(
            "Per-band floor on {survey}_{band}_n_inputs, e.g. "
            "{'g': 3.5, 'i': 4.5}. A source is kept when EVERY listed "
            "band is STRICTLY ABOVE its threshold; bands not listed "
            "are not cut on. Put thresholds BETWEEN integers: the "
            "distribution is a comb of integer spikes (uniform-coverage "
            "interiors) and a floor just above an integer deletes a "
            "whole spike. "
            "Empty disables the cut.\n\n"
            "Per band because the survey is not equally deep in all of "
            "them -- HSC's full-depth criterion is >= 4 visits in g,r "
            "and >= 6 in i,z,y -- so one global number either wastes "
            "the deep bands or guts the shallow ones. n_inputs is a "
            "Gaussian-weighted mean over the source footprint, so it "
            "is continuous, not an integer count."
        ),
    )
    bin_percentile_trim = Field[float](
        doc=(
            "Percentile trim defining each property's bin RANGE: the "
            "axis spans [trim, 100-trim] percent of the selected "
            "sample, e.g. 2.0 gives 2%-98%. Bins stay evenly spaced "
            "inside that range -- this moves the limits, it does not "
            "make equal-count bins. 0 keeps the hand-picked ranges in "
            "PROPERTY_BINS.\n\n"
            "The percentiles CANNOT be evaluated per tract: the "
            "per-tract sums are added across tracts, so every tract "
            "must bin identically. They are measured once over a "
            "sample of tracts and passed in via bin_ranges_file; this "
            "field records which trim produced them."
        ),
        default=0.0,
    )
    bin_ranges_file = Field[str](
        doc=(
            "FITS table of shared per-property bin ranges (columns: "
            "property, lo, hi) from the HSC compute_bin_ranges.py. "
            "Empty means use the ranges in PROPERTY_BINS."
        ),
        default="",
    )
    use_detection_weight = Field[bool](
        default=True,
        doc=(
            "Weight the shear by the detection weight wsel and include its "
            "response dwsel/dg (the estimator). False sets wsel = 1 and "
            "dwsel/dg = 0 in the mean-shear sums -- a diagnostic that "
            "removes the detection weighting and its selection response."
        ),
    )
    shape_weight_params = ListField[float](
        doc=(
            "Optimal shape weight ``w_opt = f1(fpfs1_s2n) * f2(esq)`` "
            "applied to the selected catalog before the sums: "
            "``fpfs1_e{1,2} <- w_opt * e`` and ``fpfs1_de{i}_dg{j} <- "
            "w_opt * de + dw_opt/dg_j * e`` (chain rule through "
            "``fpfs1_ds2n_dg{j}`` and ``desq_dg{j}``); wsel and esq stay "
            "as they are. Five numbers ``[amp, alpha, snr0, beta, "
            "esq_scale]`` (four = amp 1): ``f1(s) = amp * (s/50)**beta / "
            "(1 + (snr0/s)**alpha)``, ``f2(v) = exp(-v/esq_scale)``; f2 "
            "never reaches zero, there is no cut on |e|. Empty (default) "
            "leaves the shape unweighted. Do not set it when MergePipe "
            "already applied the same weight."
        ),
        default=[],
    )
    catalog_shape_weight_params = ListField[float](
        doc=(
            "The w_opt parameters MergePipe already applied to the merged "
            "shape columns (shape_weight_target 'shape'); same layout as "
            "shape_weight_params. Empty (default): the merged shapes carry "
            "no w_opt (unweighted merge, or w_opt folded into wsel). Only "
            "the histograms use it, to divide w_opt out."
        ),
        default=[],
    )
    hist_shape_weighted = Field[bool](
        default=False,
        doc=(
            "Shape and response histograms (abs_e1, abs_e2, response, "
            "mag_response) of the w_opt-weighted shape (True) or of the "
            "unweighted shape (False). Combined with "
            "catalog_shape_weight_params / shape_weight_params to decide "
            "whether w_opt is divided out; True needs one of them set."
        ),
    )
    psf_fwhm_max = Field[float](
        doc=(
            "Basic selection: keep i-band PSF FWHM < psf_fwhm_max "
            "[arcsec] (from the ext_shapeHSM moment columns; skipped "
            "with a warning when the catalog does not carry them; "
            "<= 0 disables)."
        ),
        default=0.8,
    )

    def validate(self):
        super().validate()
        if len(self.shape_weight_params) != 0:
            parse_shape_weight_params(self.shape_weight_params)
        if len(self.catalog_shape_weight_params) != 0:
            parse_shape_weight_params(self.catalog_shape_weight_params)
            if len(self.shape_weight_params) != 0:
                raise ValueError(
                    "catalog_shape_weight_params says the merged shapes "
                    "already carry w_opt; shape_weight_params would apply "
                    "it twice"
                )
        if self.hist_shape_weighted and not self.shape_weight_in_catalog():
            raise ValueError(
                "hist_shape_weighted needs w_opt: set "
                "catalog_shape_weight_params or shape_weight_params"
            )

    def shape_weight_in_catalog(self) -> list[float]:
        """w_opt parameters the shape columns carry after run() applies
        shape_weight_params ([] = unweighted shapes)."""
        return list(self.catalog_shape_weight_params) or list(
            self.shape_weight_params
        )


class ShearStatsPipe(PipelineTask):
    """Mean-shear null tests and sanity histograms for one tract."""

    _DefaultName = "ShearStatsPipe"
    ConfigClass = ShearStatsPipeConfig

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        assert isinstance(self.config, ShearStatsPipeConfig)

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)
        outputs = self.run(catalog=inputs["mergedCatalog"])
        butlerQC.put(outputs, outputRefs)

    def _col(self, suffix: str) -> str:
        """``lsst_i_mag_fpfs1`` from ``i_mag_fpfs1`` (the magnitude kind
        follows ``config.mag_kind``)."""
        assert isinstance(self.config, ShearStatsPipeConfig)
        return "%s_%s" % (self.config.survey, self._mag_kind(suffix))

    def _mag_kind(self, expr: str) -> str:
        """Point the ``_mag_fpfs1`` / ``_flux_fpfs1_err`` columns of ``expr``
        at config.mag_kind / config.flux_err_kind."""
        assert isinstance(self.config, ShearStatsPipeConfig)
        return expr.replace(
            "_mag_fpfs1", "_mag_" + self.config.mag_kind
        ).replace(
            "_flux_fpfs1_err", "_flux_%s_err" % self.config.flux_err_kind
        )

    def _localize(self, expr: str) -> str:
        """Bind a registry expression to this survey.

        Registry entries carry one placeholder so the same definitions
        serve any survey: ``SURVEY_`` for the column prefix (``hsc_``,
        ``lsst_``).

        There is no pixel-scale placeholder: the ext_shapeHSM PSF second
        moments are in ARCSEC**2 in every catalog this task reads (DP2
        converts at measurement time; the HSC PDR3 catalogs were converted
        in place), so a FWHM is ``2.3548 * sqrt(0.5*(xx+yy))`` as is.
        """
        assert isinstance(self.config, ShearStatsPipeConfig)
        return self._mag_kind(expr).replace(
            "SURVEY_", self.config.survey + "_"
        )

    def _bin_ranges(self) -> dict:
        """``{property: (lo, hi)}`` from ``config.bin_ranges_file``."""
        assert isinstance(self.config, ShearStatsPipeConfig)
        cached = getattr(self, "_bin_ranges_cache", None)
        if cached is not None:
            return cached
        out: dict = {}
        path = self.config.bin_ranges_file
        if path:
            from astropy.table import Table

            tab = Table.read(path)
            for row in tab:
                out[str(row["property"])] = (float(row["lo"]),
                                             float(row["hi"]))
            self.log.info(
                "bin ranges for %d properties from %s (trim %.3g%%)",
                len(out), path, self.config.bin_percentile_trim,
            )
        self._bin_ranges_cache = out
        return out

    def _deredden(self, cat: NDArray) -> NDArray:
        """Copy of ``cat`` with a_{survey}_{band} subtracted from each
        ``{survey}_{band}_mag_{kind}`` column (fpfs1 / gauss1 / gauss2 ...);
        mag errors and shear derivatives are unchanged by a constant."""
        cat = cat.copy()
        pre = self.config.survey + "_"
        names = cat.dtype.names or ()
        done = []
        for col in names:
            if not col.startswith(pre) or "_mag_" not in col:
                continue
            band, kind = col[len(pre):].split("_mag_", 1)
            if "_" in kind or "_" in band:  # skip *_mag_*_err and dmag
                continue
            acol = "a_%s%s" % (pre, band)
            if acol not in names:
                raise RuntimeError(
                    "deredden is set but the catalog has no %s for %s" % (acol, col)
                )
            cat[col] = cat[col] - cat[acol]
            done.append(col)
        self.log.info("dereddened %d magnitude columns: %s", len(done), done)
        return cat

    def _select(self, cat: NDArray) -> NDArray:
        """The basic source selection (cluster-test cuts)."""
        assert isinstance(self.config, ShearStatsPipeConfig)
        mag = np.asarray(cat[self._col("i_mag_fpfs1")], dtype=np.float64)
        snr_col = self.config.snr_column or self._col("i_s2n_fpfs1")
        snr = np.asarray(cat[snr_col], dtype=np.float64)
        esq = np.asarray(cat["esq"], dtype=np.float64)
        mval = np.asarray(cat["n_mask_base"], dtype=np.float64)
        m00 = np.asarray(cat["fpfs1_m00"], dtype=np.float64)
        m20 = np.asarray(cat["fpfs1_m20"], dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            trace = (m00 + m20) / m00
        sel = (
            np.isfinite(mag)
            & (mag < self.config.mag_max)
            & (snr > self.config.snr_min)
            & (esq < self.config.esq_max)
            & (mval < self.config.n_mask_base_max)
            & (trace > self.config.trace_min)
        )
        if self.config.snr_max > 0:
            smax = np.asarray(cat[self.config.snr_max_column], dtype=np.float64)
            sel &= smax < self.config.snr_max
        if self.config.psf_fwhm_max > 0:
            xx_col = self._localize(_XX)
            yy_col = self._localize(_YY)
            if xx_col in cat.dtype.names and yy_col in cat.dtype.names:
                fwhm = 2.3548200 * np.sqrt(0.5 * (
                    np.asarray(cat[xx_col], dtype=np.float64)
                    + np.asarray(cat[yy_col], dtype=np.float64)
                ))
                sel &= fwhm < self.config.psf_fwhm_max
            else:
                self.log.warning(
                    "PSF FWHM cut skipped: no %s in the catalog", xx_col
                )

        # Per-band magnitude sanity cut (see mag_max_bands).
        for band, hi in sorted(self.config.mag_max_bands.items()):
            col = self._col("%s_mag_fpfs1" % band)
            if col not in (cat.dtype.names or ()):
                self.log.warning(
                    "magnitude cut skipped for band %s: no %s", band, col
                )
                continue
            m = np.asarray(cat[col], dtype=np.float64)
            sel &= np.isfinite(m) & (m < hi)

        # Per-band S/N floor, on top of the snr_min cut.
        for band, lo in sorted(self.config.snr_min_bands.items()):
            col = self._col("%s_s2n_fpfs1" % band)
            if col not in (cat.dtype.names or ()):
                self.log.warning(
                    "S/N cut skipped for band %s: no %s", band, col
                )
                continue
            sb = np.asarray(cat[col], dtype=np.float64)
            sel &= np.isfinite(sb) & (sb > lo)

        # Per-band flux-error window (a depth/seeing selection).
        for band in sorted(
            set(self.config.flux_err_min_bands)
            | set(self.config.flux_err_max_bands)
        ):
            col = self._col("%s_flux_fpfs1_err" % band)
            if col not in (cat.dtype.names or ()):
                self.log.warning(
                    "flux_err cut skipped for band %s: no %s", band, col
                )
                continue
            fe = np.asarray(cat[col], dtype=np.float64)
            lo = self.config.flux_err_min_bands.get(band)
            hi = self.config.flux_err_max_bands.get(band)
            sel &= np.isfinite(fe)
            if lo is not None:
                sel &= fe > lo
            if hi is not None:
                sel &= fe < hi

        # Per-band PSF FWHM window. A band with no HSM columns is
        # skipped loudly instead of silently emptying the selection.
        names = cat.dtype.names or ()
        for band in sorted(
            set(self.config.psf_fwhm_min_bands) | set(self.config.psf_fwhm_max_bands)
        ):
            bxx = self._col("%s_ext_shapeHSM_HsmPsfMoments_xx" % band)
            byy = self._col("%s_ext_shapeHSM_HsmPsfMoments_yy" % band)
            if bxx not in names or byy not in names:
                self.log.warning(
                    "PSF FWHM cut skipped for band %s: no %s", band, bxx
                )
                continue
            fwhm = 2.3548200 * np.sqrt(0.5 * (
                np.asarray(cat[bxx], dtype=np.float64)
                + np.asarray(cat[byy], dtype=np.float64)
            ))
            lo = self.config.psf_fwhm_min_bands.get(band)
            hi = self.config.psf_fwhm_max_bands.get(band)
            if lo is not None:
                sel &= fwhm > lo
            if hi is not None:
                sel &= fwhm < hi

        # Colour window, |m_b1 - m_b2| < limit.
        for pair, hi in sorted(self.config.color_abs_max.items()):
            try:
                b1, b2 = pair.split("-")
            except ValueError:
                raise ValueError(
                    "color_abs_max key %r is not of the form 'b1-b2'"
                    % pair
                ) from None
            c1 = self._col("%s_mag_fpfs1" % b1)
            c2 = self._col("%s_mag_fpfs1" % b2)
            if c1 not in names or c2 not in names:
                self.log.warning(
                    "colour cut skipped for %s: no %s / %s", pair, c1, c2
                )
                continue
            col = (np.asarray(cat[c1], dtype=np.float64)
                   - np.asarray(cat[c2], dtype=np.float64))
            sel &= np.isfinite(col) & (np.abs(col) < hi)

        # PSF ellipticity window, per band and per component.
        for comp, limits in (("e1", self.config.psf_e1_abs_max_bands),
                             ("e2", self.config.psf_e2_abs_max_bands)):
            for band, hi in sorted(limits.items()):
                bxx = self._col("%s_ext_shapeHSM_HsmPsfMoments_xx" % band)
                byy = self._col("%s_ext_shapeHSM_HsmPsfMoments_yy" % band)
                bxy = self._col("%s_ext_shapeHSM_HsmPsfMoments_xy" % band)
                if bxx not in names or byy not in names or bxy not in names:
                    self.log.warning(
                        "PSF %s cut skipped for band %s: no %s",
                        comp, band, bxx
                    )
                    continue
                xx = np.asarray(cat[bxx], dtype=np.float64)
                yy = np.asarray(cat[byy], dtype=np.float64)
                with np.errstate(invalid="ignore", divide="ignore"):
                    if comp == "e1":
                        e = (xx - yy) / (xx + yy)
                    else:
                        e = 2.0 * np.asarray(cat[bxy], dtype=np.float64) \
                            / (xx + yy)
                sel &= np.isfinite(e) & (np.abs(e) < hi)

        # 4th-order PSF e4_1 = M40 - M04 window, per band.
        for band in sorted(
            set(self.config.psf_e4_1_min_bands) | set(self.config.psf_e4_1_max_bands)
        ):
            c40 = self._col("%s_ext_shapeHSM_HigherOrderMomentsPSF_40" % band)
            c04 = self._col("%s_ext_shapeHSM_HigherOrderMomentsPSF_04" % band)
            if c40 not in names or c04 not in names:
                self.log.warning(
                    "PSF e4_1 cut skipped for band %s: no %s", band, c40
                )
                continue
            e4 = (np.asarray(cat[c40], dtype=np.float64)
                  - np.asarray(cat[c04], dtype=np.float64))
            lo = self.config.psf_e4_1_min_bands.get(band)
            hi = self.config.psf_e4_1_max_bands.get(band)
            if lo is not None:
                sel &= np.isfinite(e4) & (e4 > lo)
            if hi is not None:
                sel &= np.isfinite(e4) & (e4 < hi)

        # 4th-order PSF e4_2 = 2 (M31 + M13) window, per band.
        for band in sorted(
            set(self.config.psf_e4_2_min_bands) | set(self.config.psf_e4_2_max_bands)
        ):
            c31 = self._col("%s_ext_shapeHSM_HigherOrderMomentsPSF_31" % band)
            c13 = self._col("%s_ext_shapeHSM_HigherOrderMomentsPSF_13" % band)
            if c31 not in names or c13 not in names:
                self.log.warning(
                    "PSF e4_2 cut skipped for band %s: no %s", band, c31
                )
                continue
            e4 = 2.0 * (np.asarray(cat[c31], dtype=np.float64)
                        + np.asarray(cat[c13], dtype=np.float64))
            lo = self.config.psf_e4_2_min_bands.get(band)
            hi = self.config.psf_e4_2_max_bands.get(band)
            if lo is not None:
                sel &= np.isfinite(e4) & (e4 > lo)
            if hi is not None:
                sel &= np.isfinite(e4) & (e4 < hi)

        # 4th-order PSF size window, per band.
        for band in sorted(
            set(self.config.psf_m4_min_bands) | set(self.config.psf_m4_max_bands)
        ):
            cols = [
                self._col("%s_ext_shapeHSM_HigherOrderMomentsPSF_%s" % (band, k))
                for k in ("40", "04", "22")
            ]
            if any(c not in names for c in cols):
                self.log.warning(
                    "PSF 4th-order size cut skipped for band %s: no %s",
                    band, cols[0]
                )
                continue
            m4 = (np.asarray(cat[cols[0]], dtype=np.float64)
                  + np.asarray(cat[cols[1]], dtype=np.float64)
                  + 2.0 * np.asarray(cat[cols[2]], dtype=np.float64))
            lo = self.config.psf_m4_min_bands.get(band)
            hi = self.config.psf_m4_max_bands.get(band)
            if lo is not None:
                sel &= np.isfinite(m4) & (m4 > lo)
            if hi is not None:
                sel &= np.isfinite(m4) & (m4 < hi)

        # Coadd-depth floor, per band (inclusive).
        for band, lo in sorted(self.config.n_inputs_min_bands.items()):
            col = self._col("%s_n_inputs" % band)
            if col not in names:
                self.log.warning(
                    "n_inputs cut skipped for band %s: no %s", band, col
                )
                continue
            sel &= np.asarray(cat[col], dtype=np.float64) > lo
        for band, hi in sorted(self.config.n_inputs_max_bands.items()):
            col = self._col("%s_n_inputs" % band)
            if col not in names:
                self.log.warning(
                    "n_inputs ceiling skipped for band %s: no %s", band, col
                )
                continue
            sel &= np.asarray(cat[col], dtype=np.float64) < hi
        return sel

    def hist_shape_catalog(self, cat: NDArray) -> NDArray:
        """``cat`` with the shape columns as the histograms want them.

        ``cat`` is a catalog whose shapes are in the state run() sums
        them in (w_opt from catalog_shape_weight_params or
        shape_weight_params, or none).  With hist_shape_weighted False and
        a w_opt present it is divided out on a copy; otherwise ``cat`` is
        returned as is.  Also used by the DP2 footprint maps.
        """
        assert isinstance(self.config, ShearStatsPipeConfig)
        params = self.config.shape_weight_in_catalog()
        if self.config.hist_shape_weighted or not params:
            return cat
        out = cat.copy()
        remove_optimal_shape_weight(out, params)
        return out

    def run(self, *, catalog) -> Struct:
        assert isinstance(self.config, ShearStatsPipeConfig)
        # ArrowAstropy inputs arrive as astropy Tables; scripts may pass
        # numpy structured arrays directly.
        if hasattr(catalog, "as_array"):
            cat = np.asarray(catalog.as_array())
        else:
            cat = np.asarray(catalog)
        if self.config.deredden:
            cat = self._deredden(cat)

        cat = cat[self._select(cat)]
        self.log.info("selected %d sources", len(cat))
        if len(self.config.shape_weight_params) != 0:
            # e <- w_opt e on the (copied) selected catalog for the sums;
            # the histograms follow hist_shape_weighted.
            apply_optimal_shape_weight(cat, self.config.shape_weight_params)
            self.log.info(
                "applied optimal shape weight %s",
                list(self.config.shape_weight_params),
            )

        # Same estimator pieces as the cluster test.
        e1 = np.asarray(cat["fpfs1_e1"], dtype=np.float64)
        e2 = np.asarray(cat["fpfs1_e2"], dtype=np.float64)
        if self.config.use_detection_weight:
            w = np.asarray(cat["wsel"], dtype=np.float64)
            dw1 = np.asarray(cat["dwsel_dg1"], dtype=np.float64)
            dw2 = np.asarray(cat["dwsel_dg2"], dtype=np.float64)
        else:
            w = np.ones(len(cat))
            dw1 = dw2 = np.zeros(len(cat))
        we1 = w * e1
        we2 = w * e2
        r1 = np.asarray(cat["fpfs1_de1_dg1"], dtype=np.float64) * w + dw1 * e1
        r2 = np.asarray(cat["fpfs1_de2_dg2"], dtype=np.float64) * w + dw2 * e2

        stats_rows = []
        spans = self._bin_ranges()
        for name, axis in PROPERTY_BINS.items():
            expr, edges = _axis_edges(axis, spans.get(name))
            expr = self._localize(expr)
            if len(edges) < 2:
                continue
            try:
                x = _eval_columns(cat, expr)
            except KeyError as err:
                self.log.warning(
                    "property %r skipped: missing column %s", name, err
                )
                continue
            good = np.isfinite(x)
            idx = np.digitize(x[good], edges) - 1
            inside = (idx >= 0) & (idx < len(edges) - 1)
            idx = idx[inside]
            block = np.zeros(len(edges) - 1, dtype=MEANSHEAR_DTYPE)
            block["property"] = name
            block["bin"] = np.arange(len(edges) - 1)
            block["x_min"] = edges[:-1]
            block["x_max"] = edges[1:]
            block["n_gal"] = np.bincount(idx, minlength=len(edges) - 1)
            sums = {
                "sum_w": w[good][inside],
                "sum_wx": (w * x)[good][inside],
                "sum_we1": we1[good][inside],
                "sum_we2": we2[good][inside],
                "sum_r1": r1[good][inside],
                "sum_r2": r2[good][inside],
            }
            for col, values in sums.items():
                block[col] = np.bincount(
                    idx, weights=values, minlength=len(edges) - 1
                )
            stats_rows.append(block)
        mean_shear = (
            np.concatenate(stats_rows) if stats_rows
            else np.zeros(0, dtype=MEANSHEAR_DTYPE)
        )

        hcat = self.hist_shape_catalog(cat)
        hist_rows = []
        for name, axis in HIST_BINS.items():
            expr, edges = _axis_edges(axis)
            expr = self._localize(expr)
            try:
                x = _eval_columns(hcat, expr)
            except KeyError as err:
                self.log.warning(
                    "histogram %r skipped: missing column %s", name, err
                )
                continue
            counts, _ = np.histogram(x[np.isfinite(x)], bins=edges)
            block = np.zeros(len(counts), dtype=HIST_DTYPE)
            block["name"] = name
            block["ix"] = np.arange(len(counts))
            block["iy"] = -1
            block["x_min"] = edges[:-1]
            block["x_max"] = edges[1:]
            block["y_min"] = np.nan
            block["y_max"] = np.nan
            block["count"] = counts
            hist_rows.append(block)
        for name, (xaxis, yaxis) in HIST2D_BINS.items():
            xexpr, xedges = _axis_edges(xaxis)
            yexpr, yedges = _axis_edges(yaxis)
            xexpr = self._localize(xexpr)
            yexpr = self._localize(yexpr)
            try:
                x = _eval_columns(hcat, xexpr)
                y = _eval_columns(hcat, yexpr)
            except KeyError as err:
                self.log.warning(
                    "2-D histogram %r skipped: missing column %s", name, err
                )
                continue
            good = np.isfinite(x) & np.isfinite(y)
            counts, _, _ = np.histogram2d(
                x[good], y[good], bins=(xedges, yedges)
            )
            nx, ny = counts.shape
            block = np.zeros(nx * ny, dtype=HIST_DTYPE)
            block["name"] = name
            block["ix"] = np.repeat(np.arange(nx), ny)
            block["iy"] = np.tile(np.arange(ny), nx)
            block["x_min"] = xedges[:-1][block["ix"]]
            block["x_max"] = xedges[1:][block["ix"]]
            block["y_min"] = yedges[:-1][block["iy"]]
            block["y_max"] = yedges[1:][block["iy"]]
            block["count"] = counts.astype(np.int64).ravel()
            hist_rows.append(block)
        hists = (
            np.concatenate(hist_rows) if hist_rows
            else np.zeros(0, dtype=HIST_DTYPE)
        )

        return Struct(meanShearStats=mean_shear, histStats=hists)
