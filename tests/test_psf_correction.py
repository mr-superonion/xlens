"""PSF-model correction (``psf_corrections`` of MeasureCoaddsPipe.run): the
average PSF residual per band, added to the native per-source PSF of the
forced FPFS kernels (shapes and flux_fpfs*), which is then normalised to
unit sum (anacal.fpfs.process_image).  Detection, the PSF stamps and
flux_gauss* use the uncorrected PSF.
"""
import numpy as np
import pytest

from xlens.processor.measure_coadds import MeasureCoaddsPipe, MeasureCoaddsPipeConfig
from xlens.utils.handle import make_exposure_handles

from test_sim_measure_multiband import BANDS, PATCH_ID, TRACT_ID, scene  # noqa: F401


def _correction(scale=1.0):
    yy, xx = np.mgrid[-12:13, -12:13]
    r2 = xx * xx + yy * yy
    return scale * (2e-3 * np.exp(-r2 / 8.0) - 1e-3 * np.exp(-r2 / 30.0))


def _config(psf_model_type="object"):
    config = MeasureCoaddsPipeConfig()
    config.anacal.force_size = False
    config.anacal.num_epochs = 0
    config.anacal.do_noise_bias_correction = False
    config.anacal.psf_model_type = psf_model_type
    config.fpfs.sigma_shapelets1 = 0.38 * np.sqrt(2.0)
    config.fpfs.do_noise_bias_correction = False
    config.detection_bands = BANDS
    config.validate()
    return config


def _run(scene, psf_corrections, psf_model_type="object"):  # noqa: F811
    handles = make_exposure_handles(
        scene.exposures, tract=TRACT_ID, patch=PATCH_ID, skyMap=scene.skymap,
    )
    return MeasureCoaddsPipe(config=_config(psf_model_type)).run(
        exposure_handles_dict=handles,
        corr_array=None,
        skyMap=scene.skymap,
        tract=TRACT_ID,
        patch=PATCH_ID,
        psf_corrections=psf_corrections,
    ).anacalCatalog


def _is_corrected(name, band):
    """columns of ``band`` measured with the corrected PSF: every FPFS
    kernel (shapes and flux_fpfs*)"""
    return f"_{band}_" in name and "fpfs" in name


def test_pipe_psf_correction(scene):  # noqa: F811
    base = _run(scene, None)
    # a zero correction only normalises the (already ~unit-sum) PSFs
    zero = np.zeros((25, 25))
    same = _run(scene, {b: zero for b in BANDS})
    assert same.dtype == base.dtype and len(same) == len(base)
    for name in base.dtype.names:
        np.testing.assert_allclose(same[name], base[name], rtol=1e-6, atol=1e-9, err_msg=name)

    # i only: the same detections; only the i-band FPFS columns change --
    # flux_gauss, the other bands and the detection columns stay as they were
    out = _run(scene, {"i": _correction()})
    assert out.dtype == base.dtype and len(out) == len(base)
    changed = [n for n in base.dtype.names if _is_corrected(n, "i")]
    assert any(n.endswith("fpfs1_e1") for n in changed)
    for name in base.dtype.names:
        if name not in changed:
            np.testing.assert_array_equal(out[name], base[name], err_msg=name)
    e1 = next(n for n in changed if n.endswith("fpfs1_e1"))
    assert not np.allclose(out[e1], base[e1])


def test_correction_needs_object_psf(scene):  # noqa: F811
    with pytest.raises(ValueError, match="psf_model_type='object'"):
        _run(scene, {"i": _correction()}, psf_model_type="cell")

