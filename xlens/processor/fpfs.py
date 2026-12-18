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

"""FPFS shape measurement task wrapping :mod:`anacal.fpfs`.

Provides :class:`FpfsMeasurementTask`, a Rubin-style ``Task`` that measures
FPFS shapelet moments from coadd exposures and returns structured catalogs
ready for shear estimation.
"""

from typing import Any

import dataclasses

import anacal
import numpy as np
from lsst.pex.config import (
    ChoiceField,
    Config,
    Field,
    FieldValidationError,
    ListField,
)
from lsst.pipe.base import Task
from numpy.typing import NDArray

from .. import utils
from ..utils.constants import FPFS_C0
from ..utils.random import num_rot


class FpfsMeasurementConfig(Config):
    """Configuration for :class:`FpfsMeasurementTask`."""

    npix = Field[int](
        doc="number of pixels in stamp [pixel]",
        default=64,
    )
    sigma_shapelets1 = Field[float](
        doc=(
            "MINIMUM size [arcsec] of the shapelet kernel of the forced "
            "measurement with kernel_size_from = 'psf'. The kernel follows "
            "each band's PSF: sqrt(2) times the band's PSF-derived width "
            "(metadetect's fitgauss target), floored at this value -- so "
            "bands and cells measure with different kernels wherever the "
            "PSF is broad, and with this value where it is sharp. REQUIRED "
            "(> 0) for 'psf' whenever the fpfs subtask runs; the "
            "galaxy-sized kernels have no minimum and ignore it."
        ),
        optional=True,
        default=-1,
    )
    sigma_shapelets2 = Field[float](
        doc="Shapelet's Gaussian kernel for the second measurement [arcsec]",
        optional=True,
        default=-1,
    )
    sigma_psf = Field[float](
        doc=(
            "Reconvolution PSF width [arcsec] of the m00 -> flux conversion "
            "(anacal.fpfs.m00_to_flux): the flux columns are then the "
            "Gaussian-aperture flux of the deconvolved image reconvolved "
            "with this Gaussian, in the window "
            "sqrt(sigma_shapelets^2 - sigma_psf^2), normalised as the "
            "former flux_gauss columns were (flux = m00 4 pi sigma_w^2). "
            "Must be smaller than every kernel size in use. <= 0 is the "
            "symmetric split sigma_shapelets / sqrt(2), flux = m00 2 pi "
            "sigma_shapelets^2 (the total flux of a point source)."
        ),
        default=-1,
    )
    flux_gauss_sigmas = ListField[float](
        doc=(
            "Kernel sizes [arcsec] of the extra flux-only kernels measured "
            "in the fpfs1 pass (anacal.fpfs.FpfsConfig.flux_gauss_sigmas): "
            "the i-th gives the per-band family flux_gauss{i+1}, "
            "dflux_gauss{i+1}_dg{1,2}, flux_gauss{i+1}_err, s2n_gauss{i+1}, "
            "ds2n_gauss{i+1}_dg{1,2} (plus the magnitudes), the "
            "Gaussian-aperture flux in the window "
            "sqrt(sigma^2 - flux_gauss_sigma_psf^2) of the image reconvolved "
            "with flux_gauss_sigma_psf. These kernels are FIXED: unlike the "
            "shapelet kernel they do not follow the band's PSF, so the "
            "flux_gauss fluxes of different bands and cells share one "
            "aperture. The first default, flux_gauss_sigma_psf * sqrt(2) = "
            "0.566, is the symmetric split, for which a point source reads "
            "its total flux. Empty disables them."
        ),
        default=[0.4 * 2.0**0.5, 0.70],
    )
    flux_gauss_sigma_psf = Field[float](
        doc=(
            "Reconvolution PSF width [arcsec] of the flux_gauss conversion; "
            "must be smaller than every flux_gauss_sigmas."
        ),
        default=0.4,
    )
    c0 = Field[float](
        doc=(
            "C0 normalisation in ``e = m22c / (m00 + c0)``, on the fixed AB "
            "nanojansky flux scale (MAG_ZERO_AB). Defaults to AnaCal's own "
            "``FpfsConfig.c0`` via ``xlens.utils.constants.FPFS_C0``."
        ),
        default=FPFS_C0,
    )
    kmax_thres = Field[float](
        doc="threshold to determine the maximum k in Fourier space",
        default=1e-12,
    )
    kernel_size_from = ChoiceField[str](
        doc=(
            "Where the size of the fpfs1 kernel comes from. With 'fpfs' and "
            "'model' every galaxy has its own size, sigma^2 = 2 sigma_PSF^2 "
            "+ sigma_g^2: sigma_PSF is the PSF width of the band being "
            "measured and sigma_g^2 the galaxy's variance from the detection "
            "catalog, the same in every band, whose shear response enters "
            "every response. "
            "flux_fpfs1 is then 4 pi (sigma^2 - sigma_PSF^2) m00, the total "
            "flux of a Gaussian galaxy (sigma_psf must stay unset), and the "
            "columns fpfs1_sigma and fpfs1_dsigma_dg1/2 are added. "
            "With 'fpfs' flux_fpfs1_err includes the noise of the size "
            "(fpfs_size2_err); with 'model' that is not known, so it is the "
            "uncertainty at the given size and dflux_fpfs1_err_dg1/2 are "
            "zero."
        ),
        default="psf",
        allowed={
            "psf": "the band's PSF: sqrt(2) x its width, for every source",
            "fpfs": "the FPFS moments m0, m2 of the detection stage (fpfs_size2)",
            "model": "the Gaussian model fit of the detection stage, (mxx + myy) / 2",
        },
    )
    galaxy_sigma_max = Field[float](
        doc=(
            "Smooth cap [arcsec] of the galaxy size sigma_g that the "
            "galaxy-sized kernels add to the PSF's; sizes below 1 / 1.2 of "
            "it (1 arcsec by default) are used as they are. It does not depend on "
            "the PSF, so a capped galaxy has the same size in every band."
        ),
        default=anacal.fpfs.GALAXY_SIGMA_MAX,
    )
    shape_order = ChoiceField[int](
        doc=(
            "Order of the FPFS shear estimator (anacal.fpfs.FpfsConfig."
            "shape_order): 2 measures the 9 shapelet modes through m44, "
            "enough for e = m22 / (m00 + c0), its response and the "
            "trace-size response dm20/dg; the q1, q2, dq*_dg* and "
            "dm42*_dg* columns are then NaN.  4 measures the 12 modes "
            "through m64 and fills the 4th-order estimator q too.  The "
            "catalog columns are the same either way."
        ),
        default=2,
        allowed={
            2: "9 modes through m44: e and its response (q NaN)",
            4: "12 modes through m64: e and q with their responses",
        },
    )
    do_noise_bias_correction = Field[bool](
        doc="whether to doulbe the noise for noise bias correction",
        default=True,
    )
    psf_model_type = Field[str](
        doc="type of psf model (choose from object, cell, patch)",
        default="patch",
    )
    noiseId = Field[int](
        doc="Noise realization id",
        default=0,
    )
    rotId = Field[int](
        doc="rotation id",
        default=0,
    )

    def validate(self):
        super().validate()
        if self.sigma_shapelets1 > 2.0:
            raise FieldValidationError(
                self.__class__.sigma_shapelets1,
                self,
                "sigma_shapelets1 in a wrong range",
            )
        if self.sigma_shapelets2 > 2.0:
            raise FieldValidationError(
                self.__class__.sigma_shapelets2,
                self,
                "sigma_shapelets2 in a wrong range",
            )
        for sg in self.flux_gauss_sigmas:
            if not 0 < sg < 3.0:
                raise FieldValidationError(
                    self.__class__.flux_gauss_sigmas,
                    self,
                    "flux_gauss_sigmas must lie in (0, 3) arcsec",
                )
            if not self.flux_gauss_sigma_psf < sg:
                raise FieldValidationError(
                    self.__class__.flux_gauss_sigma_psf,
                    self,
                    "flux_gauss_sigma_psf must be smaller than every "
                    f"flux_gauss_sigmas ({list(self.flux_gauss_sigmas)})",
                )
        if self.kernel_size_from != "psf" and self.sigma_psf > 0:
            raise FieldValidationError(
                self.__class__.sigma_psf,
                self,
                "the flux of a galaxy-sized kernel takes its reference PSF "
                "width from the band's PSF; leave sigma_psf unset",
            )
        if self.sigma_psf > 0 and self.sigma_shapelets1 > 0:
            kernels = [self.sigma_shapelets1]
            if self.sigma_shapelets2 > 0:
                kernels.append(self.sigma_shapelets2)
            if not self.sigma_psf < min(kernels):
                raise FieldValidationError(
                    self.__class__.sigma_psf,
                    self,
                    "sigma_psf must be smaller than every kernel size "
                    f"in use ({kernels})",
                )
        if self.noiseId < 0:
            raise FieldValidationError(
                self.__class__.noiseId,
                self,
                "We require noiseId >=0",
            )
        if self.rotId >= num_rot:
            raise FieldValidationError(
                self.__class__.rotId,
                self,
                "rotId needs to be smaller than 2",
            )

    def setDefaults(self):
        super().setDefaults()


# The forced FPFS shapelet kernel of a band follows that band's PSF:
# sigma = PSF_KERNEL_RATIO x the PSF-derived width (metadetect's fitgauss
# target, AnacalTask.psf_sigma_arcsec), the same widening the detection
# applies to its kernel (anacal detection_sigma).  A kernel close to the PSF
# width amplifies the deconvolved noise -- for the spectral renoising the
# assigned-response term grows as sigma_p^4 / (sigma^2 - sigma_p^2)^3.
PSF_KERNEL_RATIO = float(np.sqrt(2.0))


class FpfsMeasurementTask(Task):
    """Measure FPFS shapelet observables from coadd image data.

    Wraps :func:`anacal.fpfs.process_image` behind the Rubin ``Task``
    interface.  Call :meth:`run` with the data dict prepared by
    ``AnacalTask.prepare_data``.
    """

    _DefaultName = "FpfsMeasurementTask"
    ConfigClass = FpfsMeasurementConfig

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        assert isinstance(self.config, FpfsMeasurementConfig)
        self.fpfs_config = anacal.fpfs.FpfsConfig(
            npix=self.config.npix,
            kmax_thres=self.config.kmax_thres,
            sigma_shapelets1=self.config.sigma_shapelets1,
            sigma_shapelets2=self.config.sigma_shapelets2,
            sigma_psf=self.config.sigma_psf,
            flux_gauss_sigmas=tuple(float(s) for s in self.config.flux_gauss_sigmas),
            flux_gauss_sigma_psf=self.config.flux_gauss_sigma_psf,
            c0=self.config.c0,
            shape_order=self.config.shape_order,
            kernel_size_from=self.config.kernel_size_from,
            galaxy_sigma_max=self.config.galaxy_sigma_max,
        )
        return

    def shapelet_sigma(self, psf_sigma_arcsec: float | None) -> float:
        """Kernel 1 width [arcsec] of a point source for a PSF-derived
        width ``psf_sigma_arcsec``: PSF_KERNEL_RATIO times it.  For
        ``kernel_size_from = "psf"`` it is floored at
        ``config.sigma_shapelets1``, and is that value without a PSF
        width (None); the galaxy-sized kernels have no minimum."""
        assert isinstance(self.config, FpfsMeasurementConfig)
        fixed = float(self.config.sigma_shapelets1)
        if self.config.kernel_size_from != "psf":
            if psf_sigma_arcsec is None:
                raise ValueError("a galaxy-sized kernel needs the PSF width")
            return PSF_KERNEL_RATIO * float(psf_sigma_arcsec)
        if psf_sigma_arcsec is None:
            return fixed
        return max(fixed, PSF_KERNEL_RATIO * float(psf_sigma_arcsec))

    def _config_for(self, sigma: float):
        """The anacal FpfsConfig with kernel 1 at ``sigma``."""
        if sigma == float(self.config.sigma_shapelets1):
            return self.fpfs_config
        return dataclasses.replace(self.fpfs_config, sigma_shapelets1=sigma)

    def run(
        self,
        *,
        pixel_scale: float,
        mag_zero: float,
        noise_variance: float,
        gal_array: NDArray,
        psf_array: NDArray,
        mask_array: NDArray,
        noise_array: NDArray | None,
        noise2_array: NDArray | None = None,
        detection: NDArray | None = None,
        psf_object: utils.image.LsstPsf | None = None,
        base_column_name: str | None = None,
        begin_x: int = 0,
        begin_y: int = 0,
        n_mask_base_max: float | None = None,
        # the noise-bias correction mode and the patch noise correlation
        # function (see AnacalTask.run): handed in by the measurement
        # pipe so that detection and forced measurement share them
        renoise_mode: str = "rotate",
        renoise_c: float = 0.1,
        renoise_delta: float = 0.01,
        noise_corr: NDArray | None = None,
        noise_corrs: list | None = None,
        # PSF-derived width [arcsec] of THIS band, which the kernel starts
        # from (see shapelet_sigma); None keeps config.sigma_shapelets1
        psf_sigma_arcsec: float | None = None,
        # PSF-model correction of THIS band (the average PSF residual);
        # see anacal.fpfs.process_image
        psf_correction: NDArray | None = None,
        **kwargs,
    ):
        """Run FPFS measurement on image arrays.

        Parameters
        ----------
        pixel_scale : float
            Pixel scale in arcsec/pixel.
        mag_zero : float
            Magnitude zeropoint.
        noise_variance : float
            Per-pixel noise variance.
        gal_array : NDArray
            Galaxy image array.
        psf_array : NDArray
            PSF image array, centred on pixel ``(npix // 2, npix // 2)``
            (0-based) -- the pixel AnaCal shifts to the FFT origin.  For an
            even stamp that is half a pixel off the geometric middle; a PSF
            centred elsewhere shifts every measured position.
        mask_array : NDArray
            Bad-pixel mask array.
        noise_array : NDArray or None
            Noise realisation for noise-bias correction.
        detection : NDArray
            Detection catalog from the AnaCal detector with ``x1_det``,
            ``x2_det`` columns (in arcsec). Required: FPFS no longer
            detects internally (``anacal.fpfs.process_image`` raises
            without it).
        psf_object : LsstPsf or None
            Position-dependent PSF model.
        base_column_name : str or None
            Prefix prepended to all output column names.
        begin_x, begin_y : int
            Pixel origin offset for sub-images.
        n_mask_base_max : float or None
            Skip measurement of sources whose ``n_mask_base`` exceeds
            this masked FRACTION in [0, 1] (their output rows are
            zero-filled; applied in C++ inside ForceTask).  None
            disables the cut.  Passed in rather than configured, so
            detection and forced measurement cannot be given two
            different thresholds: the caller hands both stages the one
            value from ``config.anacal.n_mask_base_max``.
        psf_correction : NDArray or None
            PSF-model correction of this band (the average PSF residual
            image), handed to ``anacal.fpfs.process_image``: it corrects
            the FPFS kernels (shapes and flux_fpfs*) on the native
            per-source PSF; flux_gauss* stays uncorrected.  Needs a native
            per-source PSF.

        Returns
        -------
        np.ndarray
            Structured array of FPFS shape measurements.
        """
        assert isinstance(self.config, FpfsMeasurementConfig)
        if detection is not None:
            fields = [("y", np.float64), ("x", np.float64)]
            # the galaxy size of the detection stage, with its response
            size_columns = anacal.fpfs.kernel_size_columns(self.config.kernel_size_from)
            missing = [c for c in size_columns if c not in (detection.dtype.names or ())]
            if missing:
                raise ValueError(
                    f"fpfs.kernel_size_from={self.config.kernel_size_from!r} "
                    f"needs the detection columns {missing}"
                )
            fields += [(c, np.float64) for c in size_columns]
            det = np.zeros(len(detection), dtype=np.dtype(fields))
            det["x"] = detection["x1_det"] / pixel_scale - begin_x
            det["y"] = detection["x2_det"] / pixel_scale - begin_y
            for c in size_columns:
                det[c] = detection[c]
        else:
            det = None
        # Native per-source PSF: hand the C++ ForceTask the model
        # itself -- every stamp is drawn inside its GIL-released loop
        # (no Python per-galaxy drawing), and sources outside the
        # model's coverage get n_mask_base = 1.0 written back in place.
        # The 1.0 sentinel is always skipped by the C++ measurement,
        # with or without a configured n_mask_base_max cut.
        psf_model = getattr(psf_object, "native_model", None)
        psf_offset = (
            float(getattr(psf_object, "x_min", 0.0)),
            float(getattr(psf_object, "y_min", 0.0)),
        )
        n_mask_base = None
        has_mask_col = detection is not None and "n_mask_base" in (detection.dtype.names or ())
        if has_mask_col:
            n_mask_base = np.ascontiguousarray(detection["n_mask_base"], dtype=np.float32)
        elif psf_model is not None and detection is not None:
            # writable sentinel target even without a systematics mask
            n_mask_base = np.zeros(len(detection), dtype=np.float32)
        catalog = anacal.fpfs.process_image(
            fpfs_config=self._config_for(self.shapelet_sigma(psf_sigma_arcsec)),
            pixel_scale=pixel_scale,
            mag_zero=mag_zero,
            noise_variance=noise_variance,
            gal_array=gal_array,
            psf_array=psf_array,
            mask_array=mask_array,
            noise_array=noise_array,
            noise2_array=noise2_array,
            detection=det,
            psf_object=psf_object,
            base_column_name=base_column_name,
            n_mask_base=n_mask_base,
            n_mask_base_max=n_mask_base_max,
            psf_model=psf_model,
            psf_offset=psf_offset,
            renoise_mode=renoise_mode,
            renoise_c=renoise_c,
            renoise_delta=renoise_delta,
            noise_corr=(
                noise_corr if noise_corrs is None else (noise_corrs[0] if len(noise_corrs) == 1 else None)
            ),
            noise_rotated=True,
            psf_correction=psf_correction,
        )
        if psf_model is not None and n_mask_base is not None and detection is not None and has_mask_col:
            # Propagate the 1.0 sentinels the C++ wrote back into the
            # caller's catalog: no usable PSF in one band means the
            # SOURCE is unusable, so every band that runs after this
            # one skips it too.
            #
            # Bands measured BEFORE the failing one keep the values
            # they already produced -- the band loop cannot know a
            # later band will fail.  That is harmless because the
            # sentinel persists in the output ``n_mask_base`` column,
            # and any selection (config.n_mask_base_max, the analysis
            # cut at 0.035) drops the whole row on it.
            detection["n_mask_base"] = n_mask_base
        return catalog
