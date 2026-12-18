"""Fluxes, magnitudes and positions of the pipeline against the input.

The scene is made of sources whose exact answer is known: stars and
round Gaussian galaxies of chosen size, with a chosen flux in every
band, rendered with the simulator's own PSF of each band on the
simulator's exposures (its WCS, photometric calibration and variance).
``MeasureCoaddsPipe`` detects and measures them, and every check is
against the INPUT catalog -- none against another measured column.

A Gaussian-kernel flux is the total flux of one galaxy size:
flux_gauss1 of a star, flux_gauss2 of a galaxy of sigma_g^2 = 0.70^2 -
2 x 0.40^2 (0.412 arcsec), and, with a kernel sized per galaxy by the
detection stage, flux_fpfs1 of any size.
"""

from types import SimpleNamespace

import galsim
import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_sim_measure_multiband import (
    BANDS,
    GALAXY_TYPE,
    PATCH_ID,
    PIXEL_SCALE,
    TRACT_ID,
    _make_skymap,
    _make_truth,
    _measure,
)

from xlens.processor.measure_coadds import (
    MeasureCoaddsPipe,
    MeasureCoaddsPipeConfig,
)
from xlens.simulator import sim
from xlens.simulator.sim import MultibandSimConfig, MultibandSimTask
from xlens.utils.handle import make_exposure_handles

SPACING = 80     # pixels: isolated sources
MAG_ZERO_AB = 31.4
SIGMA_GAUSS2 = float(np.sqrt(0.70**2 - 2.0 * 0.40**2))
SIZES = (0.0, 0.3, SIGMA_GAUSS2, 0.5)      # 0: a star
# a different PSF in every band
PSF_FWHM = {"r": 0.90, "i": 0.70, "z": 0.80}
# AB magnitudes; the colors differ from source to source
MAG_I = (20.0, 21.0, 22.0)
COLORS = {"r": (0.2, 0.9, 1.3), "i": (0.0, 0.0, 0.0), "z": (-0.1, -0.4, -0.9)}


@pytest.fixture(scope="module")
def gaussians():
    skymap = _make_skymap()
    faint = _make_truth(skymap)[:1]
    centres = np.arange(150, 1000, SPACING)
    yy, xx = (v.ravel() for v in np.meshgrid(centres, centres, indexing="ij"))
    n = len(xx)
    truth = dict(
        x=xx.astype(float),
        y=yy.astype(float),
        sigma=np.asarray(SIZES)[np.arange(n) % len(SIZES)],
    )
    kind = (np.arange(n) // len(SIZES)) % len(MAG_I)
    exposures, psf_stamps = {}, {}
    for band in BANDS:
        truth[band] = np.asarray(MAG_I)[kind] + np.asarray(COLORS[band])[kind]
        config = MultibandSimConfig()
        config.galaxy_type = GALAXY_TYPE
        config.survey_name = "lsst"
        config.draw_image_noise = False
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(sim.psf_fwhm_defaults, band, {"lsst": PSF_FWHM[band]})
            exposure = MultibandSimTask(config=config).run(
                tract_info=skymap[TRACT_ID], patch_id=PATCH_ID, band=band,
                seed=0, truthCatalog=faint,
            ).simExposure
        box = exposure.getBBox()
        kernel = exposure.getPsf().computeKernelImage(box.getCenter())
        psf_stamps[band] = np.array(kernel.array)
        # the PSF stamp itself, so that its deconvolution is exact
        psf = galsim.InterpolatedImage(
            galsim.Image(kernel.array, scale=PIXEL_SCALE),
            x_interpolant="lanczos15", normalization="flux", flux=1.0,
        )
        flux = exposure.getPhotoCalib().getInstFluxAtZeroMagnitude() * (
            10.0 ** (-0.4 * truth[band])
        )
        image = galsim.ImageD(box.getWidth(), box.getHeight(), scale=PIXEL_SCALE)
        image.setOrigin(box.getMinX(), box.getMinY())
        for x, y, sigma, f in zip(xx, yy, truth["sigma"], flux):
            obj = psf * f
            if sigma > 0.0:
                obj = galsim.Convolve(galsim.Gaussian(sigma=sigma, flux=f), psf)
            stamp = obj.drawImage(
                nx=SPACING - 1, ny=SPACING - 1, scale=PIXEL_SCALE,
                center=galsim.PositionI(int(x), int(y)), method="no_pixel",
            )
            image[stamp.bounds] += stamp
        exposure.image.array[:] = image.array
        exposures[band] = exposure
    wcs = exposures["i"].getWcs()
    truth["ra"], truth["dec"] = wcs.pixelToSkyArray(
        truth["x"], truth["y"], degrees=True
    )
    handles = make_exposure_handles(
        exposures, tract=TRACT_ID, patch=PATCH_ID, skyMap=skymap,
    )
    catalog = _measure(handles, skymap, BANDS, size_from="fpfs")

    def sky(c):
        dra = (np.asarray(c["ra"]) + 180.0) % 360.0 - 180.0
        dec = np.asarray(c["dec"])
        return np.c_[dra * np.cos(np.deg2rad(dec)), dec] * 3600.0

    dist, index = cKDTree(sky(truth)).query(sky(catalog))
    return SimpleNamespace(
        catalog=catalog, dist=dist, n=n, index=index,
        psf_stamps=psf_stamps,
        truth={k: v[index] for k, v in truth.items()},
    )


def _input_flux(truth, band):
    return 10.0 ** (0.4 * (MAG_ZERO_AB - truth[band]))


def test_every_source_is_detected_at_its_input_position(gaussians):
    assert len(gaussians.catalog) == gaussians.n
    assert len(np.unique(gaussians.index)) == gaussians.n
    # arcsec; the sources sit on pixel centres
    assert np.max(gaussians.dist) < 1e-3


def test_matched_fluxes_are_the_input_flux(gaussians):
    """flux_gauss1 of the stars and flux_gauss2 of the 0.412 arcsec
    galaxies, in every band."""
    cat, truth = gaussians.catalog, gaussians.truth
    for size, name, rtol in (
        (0.0, "gauss1", 1e-6),
        # the rendered galaxy's own pixel sampling: measured 4.8e-5
        (SIGMA_GAUSS2, "gauss2", 1e-4),
    ):
        m = truth["sigma"] == size
        assert m.sum() >= 30
        for band in BANDS:
            np.testing.assert_allclose(
                cat[f"lsst_{band}_flux_{name}"][m],
                _input_flux(truth, band)[m], rtol=rtol, err_msg=band,
            )


def test_size_is_the_input_size(gaussians):
    """The detection stage's sigma_g^2 on the r + i + z stack."""
    np.testing.assert_allclose(
        gaussians.catalog["fpfs_size2"], gaussians.truth["sigma"] ** 2,
        rtol=0, atol=1e-4,
    )


def _expected_kernel(gaussians, band):
    """``(2 sigma_PSF,b^2, sigma_b^2)`` from the PSF of band b and the
    INPUT size: their sum, with the smooth floor of the width at the
    point-source kernel."""
    config = MeasureCoaddsPipeConfig()
    config.fpfs.kernel_size_from = "fpfs"
    base = 2.0 * MeasureCoaddsPipe(config=config).anacal.psf_sigma_arcsec(
        gaussians.psf_stamps[band], PIXEL_SCALE
    ) ** 2
    size2 = gaussians.truth["sigma"] ** 2
    eps = 0.02 * base
    return base, base + 0.5 * (size2 + np.sqrt(size2**2 + eps**2))


def test_kernel_is_the_bands_own_psf_plus_the_input_size(gaussians):
    """sigma_b^2 = 2 sigma_PSF,b^2 + sigma_g^2 with the PSF of band b and
    the input sigma_g^2, the same galaxy size in every band."""
    base = {}
    for band in BANDS:
        base[band], expected = _expected_kernel(gaussians, band)
        s2 = np.asarray(gaussians.catalog[f"lsst_{band}_fpfs1_sigma"]) ** 2
        np.testing.assert_allclose(s2, expected, rtol=1e-3, err_msg=band)
    assert base["r"] > 1.1 * base["z"] > 1.2 * base["i"]


def test_fpfs_flux_is_the_input_flux(gaussians):
    """The kernel follows the measured size, so flux_fpfs1 is the input
    flux of every galaxy.  A star comes out 2 - 1 / 1.01 = 1.0099 times
    too bright: the smooth floor lifts sigma^2 by 1% where the size is
    zero."""
    cat, truth = gaussians.catalog, gaussians.truth
    star = truth["sigma"] == 0.0
    for band in BANDS:
        ratio = cat[f"lsst_{band}_flux_fpfs1"] / _input_flux(truth, band)
        np.testing.assert_allclose(ratio[~star], 1.0, rtol=5e-4)
        np.testing.assert_allclose(ratio[star], 2.0 - 1.0 / 1.01, rtol=1e-4)


def test_magnitudes_and_colors_are_the_input_ones(gaussians):
    cat, truth = gaussians.catalog, gaussians.truth
    galaxy = truth["sigma"] > 0.0
    mag = {b: np.asarray(cat[f"lsst_{b}_mag_fpfs1"]) for b in BANDS}
    for band in BANDS:
        np.testing.assert_allclose(
            mag[band][galaxy], truth[band][galaxy], rtol=0, atol=1e-3
        )
    # The smooth floor makes the kernel slightly wider than the matched
    # one, by an amount that depends on the band's PSF: the flux of a
    # Gaussian of the input size in that kernel is known exactly.
    floor = {}
    for band in BANDS:
        base, s2 = _expected_kernel(gaussians, band)
        size2 = truth["sigma"] ** 2
        floor[band] = -2.5 * np.log10(2.0 * (s2 - 0.5 * base) / (s2 + size2))
        assert np.max(np.abs(floor[band][galaxy])) < 5e-4
    for a, b in (("r", "i"), ("i", "z")):
        np.testing.assert_allclose(
            mag[a] - mag[b],
            truth[a] - truth[b] + floor[a] - floor[b], rtol=0, atol=1e-4
        )


def test_round_sources_have_no_shape(gaussians):
    for band in BANDS:
        for e in ("e1", "e2"):
            np.testing.assert_allclose(
                gaussians.catalog[f"lsst_{band}_fpfs1_{e}"], 0.0, atol=1e-6
            )
