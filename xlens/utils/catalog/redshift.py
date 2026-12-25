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

import os
from abc import ABC, abstractmethod

import numpy as np
from scipy.integrate import simpson

from ..bands import physical_band, survey_of
from ..constants import MAG_ZERO_AB
from .utils import _resolve_cut_name, flux_to_mag

NUM_Z_GRIDS = 501
Z_MIN = 0.0
Z_MAX = 5.0
Z_GRIDS = np.linspace(Z_MIN, Z_MAX, NUM_Z_GRIDS)
PROBS = np.array([0.025, 0.16, 0.5, 0.84, 0.975], dtype=float)
INV1PZ = 1.0 / (1.0 + Z_GRIDS)  # precompute once
GAMMA_RISK = 0.15


def _delz(
    zx: np.ndarray | float,
    z_grids: np.ndarray,
    inv1pz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(delz, inv1pz_g)`` with delz = (zx - z) * inv1pz_g and
    inv1pz_g = inv1pz / gamma; zx broadcasts along a new last axis."""
    inv1pz_g = inv1pz / GAMMA_RISK
    delz = (np.asarray(zx, dtype=float)[..., None] - z_grids) * inv1pz_g
    return delz, inv1pz_g


def _loss_best(
    zx: np.ndarray | float,
    z_grids: np.ndarray,
    inv1pz: np.ndarray,
) -> np.ndarray:
    """Tanaka+18 loss = delz^2 / (1 + delz^2) = 1 - 1 / (1 + delz^2)."""
    delz, _ = _delz(zx, z_grids, inv1pz)
    delz2 = delz * delz
    return delz2 / (1.0 + delz2)


def _loss_best_derivs(
    zx: np.ndarray | float,
    z_grids: np.ndarray,
    inv1pz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(d(loss)/dzx, d^2(loss)/dzx^2)`` of the Tanaka+18 loss."""
    delz, inv1pz_g = _delz(zx, z_grids, inv1pz)
    delz2 = delz * delz
    op_delz2 = 1.0 + delz2
    # d1 = d(loss)/dzx = 2*delz / (1 + delz^2)^2 * inv1pz_g
    d1 = (2.0 * delz / (op_delz2 * op_delz2)) * inv1pz_g
    # d2 = d^2(loss)/dzx^2 = 2*(1 - 3*delz^2) / (1 + delz^2)^3 * inv1pz_g^2
    d2 = (2.0 * (1.0 - 3.0 * delz2) / (op_delz2**3)) * (inv1pz_g * inv1pz_g)
    return d1, d2


def _simpson_weights(z_grids: np.ndarray) -> np.ndarray:
    return simpson(np.eye(len(z_grids), dtype=float), x=z_grids, axis=1)


SIMPSON_W = _simpson_weights(Z_GRIDS)
LOSS_GRID = _loss_best(Z_GRIDS, Z_GRIDS, INV1PZ)


def risk(
    zx: float,
    p_norm: np.ndarray,
    z_grids: np.ndarray = Z_GRIDS,
) -> float:
    z_grids = np.asarray(z_grids, dtype=float)
    loss_vec = _loss_best(zx, z_grids, 1.0 / (1.0 + z_grids))
    return float(simpson(y=p_norm * loss_vec, x=z_grids))


def get_zbest_newton(
    p_norm: np.ndarray,
    z_grids: np.ndarray = Z_GRIDS,
    n_iter: int = 5,
    chunk: int = 1024,
) -> np.ndarray:
    """Global continuous risk minimum for 1D/2D normalised PDFs.

    chunk: number of rows to process at once.
    n_iter: number of Newton steps to polish the global minimum once the
        grid minimum is found.
    """
    z_grids = np.asarray(z_grids, dtype=float)
    # 1 / (1 + z) always comes from the input grid; the precomputed weights
    # and loss matrix are reused only when the grid is the default one
    if z_grids is Z_GRIDS or (
        z_grids.shape == Z_GRIDS.shape and np.array_equal(z_grids, Z_GRIDS)
    ):
        inv1pz, q, loss = INV1PZ, SIMPSON_W, LOSS_GRID
    else:
        inv1pz = 1.0 / (1.0 + z_grids)
        q = _simpson_weights(z_grids)
        loss = _loss_best(z_grids, z_grids, inv1pz)
    dz = float(np.max(np.diff(z_grids))) if len(z_grids) > 1 else 0.0

    p2d = np.atleast_2d(np.asarray(p_norm))
    out = np.empty(len(p2d), dtype=float)

    for i in range(0, len(p2d), chunk):
        # weight the PDFs by the Simpson integration weights
        w = np.asarray(p2d[i : i + chunk], dtype=float) * q
        norm = np.sum(w, axis=1)
        if not (np.all(np.isfinite(w)) and np.all(norm > 0.0)):
            raise ValueError("p_norm must be finite with positive integral")
        w = w / norm[:, None]

        # 1) find the interval for the global minimum of the risk on the grid,
        # then clamp so Newton searches inside the minimum-risk interval
        z0 = z_grids[np.argmin(w @ loss.T, axis=1)]
        lo = np.maximum(z_grids[0], z0 - dz)
        hi = np.minimum(z_grids[-1], z0 + dz)

        # 2) refine the redshift w/ Newton inside [lo, hi] once it's found
        z = z0.copy()
        for _ in range(n_iter):
            d1, d2 = _loss_best_derivs(z, z_grids, inv1pz)
            # r1 = ∫ p_norm(z) * d(loss)/dzx dz
            r1 = np.sum(w * d1, axis=1)
            # r2 = ∫ p_norm(z) * d^2(loss)/dzx^2 dz
            r2 = np.sum(w * d2, axis=1)
            # newton: z_{n+1} = z_n - r1 / r2, but avoid divide-by-zero
            step = np.divide(-r1, r2, out=np.zeros_like(r1), where=r2 > 1e-12)

            z = np.clip(z + step, lo, hi)

        out[i : i + chunk] = z
    return out


def get_point_estimate(
    p: np.ndarray,
    z_grids: np.ndarray = Z_GRIDS,
):
    total = float(np.sum(p))
    if (not np.isfinite(total)) or total <= 0.0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    # normalized pdf for risk
    p_norm = np.asarray(p, dtype=float) / total
    # percentiles (CDF from discrete sum)
    cdf = np.cumsum(p_norm)
    z025, z160, z500, z840, z975 = np.interp(PROBS, cdf, z_grids)
    # mode (peak on grid)
    zmode = z_grids[int(np.argmax(p))]
    zbest = float(get_zbest_newton(p_norm, z_grids)[0])
    return (zmode, z025, z160, z500, z840, z975, zbest)


def get_point_estimates_from_pdfs(
    pdfs: np.ndarray,
    z_grids: np.ndarray = Z_GRIDS,
):
    """
    Compute point estimates from PDF samples on a redshift grid.

    ``z_grids`` is the redshift grid the ``pdfs`` columns live on; it must have
    the same length as ``pdfs.shape[1]``. Defaults to the module ``Z_GRIDS``.

    Returns dict of arrays (shape (N,)):
      - zmode : z_grid[argmax p(z)]
      - z025, z160, z500, z840, z975 : CDF percentiles at [0.025, 0.16, 0.50,
        0.84, 0.975]
      - zbest : argmin_zx ∫ p_norm(z) * loss(zx,z) dz   (bounded to [z_grid[0],
        z_grid[-1]])
    """
    if pdfs.ndim != 2:
        raise ValueError(f"pdfs must be 2D (N, M); got {pdfs.shape}")
    if pdfs.shape[1] != len(z_grids):
        raise ValueError(
            f"pdfs has {pdfs.shape[1]} grid points but z_grids has {len(z_grids)}"
        )

    N = pdfs.shape[0]
    zbest = np.full(N, np.nan, dtype=float)
    zmode = np.full(N, np.nan, dtype=float)
    z025 = np.full(N, np.nan, dtype=float)
    z160 = np.full(N, np.nan, dtype=float)
    z500 = np.full(N, np.nan, dtype=float)
    z840 = np.full(N, np.nan, dtype=float)
    z975 = np.full(N, np.nan, dtype=float)
    for i, p in enumerate(pdfs):
        total = float(np.sum(p))
        if (not np.isfinite(total)) or total <= 0.0:
            continue  # skip in case invalid PDF
        cdf = np.cumsum(np.asarray(p, dtype=float) / total)
        z025[i], z160[i], z500[i], z840[i], z975[i] = np.interp(
            PROBS, cdf, z_grids
        )
        zmode[i] = z_grids[int(np.argmax(p))]
    ok = np.isfinite(zmode)  # skipped sources == NaN in zmode, zbest...
    zbest[ok] = get_zbest_newton(pdfs[ok], z_grids)
    return {
        "zmode": zmode,
        "z025": z025,
        "z160": z160,
        "z500": z500,
        "z840": z840,
        "z975": z975,
        "zbest": zbest,
    }


def get_color(
    src: np.ndarray,
    *,
    bands: tuple[str, ...] = ("lsst_g", "lsst_r", "lsst_i", "lsst_z", "lsst_y"),
    ref_band: str = "lsst_i",
    mag_zero: float = MAG_ZERO_AB,
    comp: int = 1,
    dg: float = 0.0,
    flux_name: str = "fpfs1",
    include_mag_err: bool = False,
    extinction: np.ndarray | None = None,
) -> np.ndarray:
    """
    Returns
    -------
    np.ndarray
        If include_mag_err=False: shape (N, 1 + (len(bands)-1))
          [ref_mag, (b0-b1), (b1-b2), ...]
        If include_mag_err=True: shape (N, 1 + 2*(len(bands)-1))
          [ref_mag, (b0-b1), err01, (b1-b2), err12, ...]
    """
    fn = _resolve_cut_name(flux_name)
    n = src.shape[0]

    mags: list[np.ndarray] = []
    merrs: list[np.ndarray] | None = [] if include_mag_err else None
    # Compute mag (and optionally mag_err) per band, in the same order as
    # `bands`
    for b in bands:
        flux = src[f"{b}_flux{fn}"] + dg * src[f"{b}_dflux{fn}_dg{comp}"]
        ferr = src[f"{b}_flux{fn}_err"] if merrs is not None else None
        a_ext = None if extinction is None else extinction[f"a_{b}"]
        mag, mag_err = flux_to_mag(flux, mag_zero, flux_err=ferr, a_ext=a_ext)
        mags.append(mag)
        if merrs is not None:
            merrs.append(mag_err)

    nb = len(bands) - 1
    ncols = 1 + (2 * nb if include_mag_err else nb)
    feat = np.empty((n, ncols), dtype=np.float32)
    try:
        ref_idx = bands.index(ref_band)
    except ValueError:
        raise ValueError(f"ref_band={ref_band!r} not found in bands={bands!r}")
    feat[:, 0] = mags[ref_idx]

    j = 1
    if include_mag_err:
        assert merrs is not None
        for i in range(nb):
            np.subtract(mags[i], mags[i + 1], out=feat[:, j])
            j += 1
            feat[:, j] = np.hypot(merrs[i], merrs[i + 1])
            j += 1
    else:
        for i in range(nb):
            np.subtract(mags[i], mags[i + 1], out=feat[:, j])
            j += 1
    return feat


# ------------------------
# Z-Estimator Implementations
# ------------------------


class zEstimator(ABC):
    @abstractmethod
    def get_z(
        self,
        src: np.ndarray,
        *,
        mag_zero: float = MAG_ZERO_AB,
        flux_name: str = "fpfs1",
        bands: tuple[str, ...] = ("lsst_g", "lsst_r", "lsst_i", "lsst_z", "lsst_y"),
        ref_band: str = "lsst_i",
        comp: int = 1,
        dg: float = 0.0,
        flux_name2: str | None = None,
        flux_name3: str | None = None,
        extinction: np.ndarray | None = None,
        **kwargs,
    ) -> dict:
        """Method to get redshift point estimates"""

    def get_zsel(
        self,
        src: np.ndarray,
        *,
        mag_zero: float = MAG_ZERO_AB,
        flux_name: str = "fpfs1",
        bands: tuple[str, ...] = ("lsst_g", "lsst_r", "lsst_i", "lsst_z", "lsst_y"),
        ref_band: str = "lsst_i",
        comp: int = 1,
        dg: float = 0.0,
        z_point_name: str = "zmode",
        flux_name2: str | None = None,
        flux_name3: str | None = None,
        extinction: np.ndarray | None = None,
        **kwargs,
    ):
        zout = self.get_z(
            src=src,
            mag_zero=mag_zero,
            flux_name=flux_name,
            bands=bands,
            ref_band=ref_band,
            comp=comp,
            dg=dg,
            flux_name2=flux_name2,
            flux_name3=flux_name3,
            extinction=extinction,
            **kwargs,
        )
        zpoint = zout[z_point_name]
        width95 = zout["z975"] - zout["z025"]
        return zpoint, width95


class flexzboostEstimator(zEstimator):
    """
    Wraps a FlexZBoost-like predictor object with a uniform `get_z` API.
    """

    def __init__(
        self,
        pz_obj,
        z_max: float = Z_MAX,
        nzbins: int = NUM_Z_GRIDS,
    ):
        self.pz_obj = pz_obj
        self.pz_obj.model.models.n_jobs = 1
        self.nzbins = int(nzbins)
        self.z_grids = np.linspace(Z_MIN, float(z_max), self.nzbins)

    def get_z(
        self,
        src: np.ndarray,
        *,
        mag_zero: float = MAG_ZERO_AB,
        flux_name: str = "fpfs1",
        bands: tuple[str, ...] = ("lsst_g", "lsst_r", "lsst_i", "lsst_z", "lsst_y"),
        ref_band: str = "lsst_i",
        comp: int = 1,
        dg: float = 0.0,
        flux_name2: str | None = None,
        flux_name3: str | None = None,
        include_mag_err: bool = False,
        return_pdfs: bool = False,
        extinction: np.ndarray | None = None,
        **kwargs,
    ) -> dict:
        colors = get_color(
            src,
            mag_zero=mag_zero,
            comp=comp,
            dg=dg,
            flux_name=flux_name,
            bands=bands,
            ref_band=ref_band,
            include_mag_err=include_mag_err,
            extinction=extinction,
        )
        pdfs, _ = self.pz_obj.predict(colors, n_grid=self.nzbins)
        points = get_point_estimates_from_pdfs(pdfs, z_grids=self.z_grids)
        if return_pdfs:
            points["pdfs"] = pdfs
        return points


def load_bpz_templates(
    data_path: str,
    bands: tuple[str, ...] | list[str],
    filtersets: dict[str, str] | None = None,
    spectra_name: str = "cosmossedswdust136.list",
):
    """Load BPZ template fluxes on Z_GRIDS for the given survey-prefixed bands.

    ``filtersets`` maps a survey to its on-disk BPZ filter set (default
    ``{"lsst":"comcam","euclid":"euclid"}``). The AB template files are
    named ``{SED}.{filterset}_{physical_band}.AB`` (e.g.
    ``El_B2004a.comcam_g.AB``, ``El_B2004a.euclid_vis.AB``), so a
    survey-prefixed band ``lsst_g`` resolves to filter id ``comcam_g``
    and ``euclid_vis`` to ``euclid_vis``. This handles single- and
    mixed-survey band lists.
    """
    if filtersets is None:
        filtersets = {"lsst": "comcam", "euclid": "euclid"}
    filters = [
        f"{filtersets[survey_of(b)]}_{physical_band(b)}" for b in bands
    ]
    from desc_bpz.useful_py3 import get_data, get_str, match_resol

    z = Z_GRIDS
    spectra_file = os.path.join(data_path, "SED", spectra_name)
    spectra = [s[:-4] for s in get_str(spectra_file)]
    nt = len(spectra)
    nf = len(filters)
    nz = len(z)
    flux_templates = np.zeros((nz, nt, nf))
    # # Pre-scan AB dir (kept in case you want to validate presence)
    # _ab_file_list = glob.glob(ab_dir + "/*.AB")
    # _ab_file_db = [os.path.split(x)[-1] for x in _ab_file_list]

    for i, s in enumerate(spectra):
        for j, f in enumerate(filters):
            model = f"{s}.{f}.AB"
            model_path = os.path.join(data_path, "AB", model)
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Cannot find template model: {model_path}")
            zo, f_mod_0 = get_data(model_path, (0, 1))
            flux_templates[:, i, j] = match_resol(zo, f_mod_0, z)
    return flux_templates


class bpzEstimator(zEstimator):
    """
    Wraps BPZ template/prior configuration with a uniform `get_z` API.
    """

    def __init__(
        self,
        flux_templates: np.ndarray,
        prior_dict: dict,
        zp_errors,
    ):
        """
        Parameters
        ----------
        flux_templates : array, shape (NZ, NT, NF)
        prior_dict : dict
        zp_errors : zero-point mag errors per band, same order as `bands`
        """
        self.flux_templates = flux_templates
        self.prior_dict = prior_dict
        self.zp_errors = np.array(zp_errors, dtype=float)

    def _measure_one_source(
        self,
        flux: np.ndarray,
        flux_err: np.ndarray,
        mag_0: float,
    ):
        from desc_bpz.bpz_tools_py3 import p_c_z_t
        from desc_bpz.prior_from_dict import prior_function

        nt = self.flux_templates.shape[1]
        pczt = p_c_z_t(flux, flux_err, self.flux_templates)
        L = pczt.likelihood
        P = prior_function(Z_GRIDS, mag_0, self.prior_dict, nt)
        post = L * P
        pdf = post.sum(axis=1)
        return pdf

    def get_z(
        self,
        src: np.ndarray,
        *,
        mag_zero: float = MAG_ZERO_AB,
        flux_name: str = "fpfs1",
        bands: tuple[str, ...] = ("lsst_g", "lsst_r", "lsst_i", "lsst_z", "lsst_y"),
        ref_band: str = "lsst_i",
        comp: int = 1,
        dg: float = 0.0,
        return_pdfs: bool = False,
        extinction: np.ndarray | None = None,
        **kwargs,
    ) -> dict:

        fn = _resolve_cut_name(flux_name)
        # Per-band magnitudes from the SAME smooth ``flux_to_mag`` used
        # for the FlexZBoost features, so the flux -> mag -> pseudo-flux
        # path is identical between training and measurement.
        mags = []
        merrs = []
        for b in bands:
            flux = src[f"{b}_flux{fn}"] + dg * src[f"{b}_dflux{fn}_dg{comp}"]
            ferr = src[f"{b}_flux{fn}_err"]
            a_ext = None if extinction is None else extinction[f"a_{b}"]
            mag, mag_err = flux_to_mag(flux, mag_zero, flux_err=ferr, a_ext=a_ext)
            mags.append(mag)
            merrs.append(mag_err)

        mags = np.array(mags).T
        merrs = np.array(merrs).T

        from desc_bpz.bpz_tools_py3 import e_mag2frac

        zp_frac = e_mag2frac(np.array(self.zp_errors))

        # Derive the AB pseudo-flux (zeropoint 0, where the templates live) and
        # its error from the magnitude, the standard BPZ conversion. mag_err is
        # clipped at 70 before e_mag2frac (10**(0.4*70)=1e28) so a smoothly
        # truncated non-detection (huge mag_err) gives a huge but finite error
        # (>>1) -> the band is dropped by ``p_c_z_t``, without float overflow.
        flux = 10.0 ** (-0.4 * mags)
        flux_err = flux * e_mag2frac(np.minimum(merrs, 70.0))
        add_err = (zp_frac * flux) ** 2
        flux_err = np.sqrt(flux_err**2 + add_err)

        mag0 = mags[:, bands.index(ref_band)]
        del mags, merrs

        ng = len(src)

        pdfs = np.stack(
            [self._measure_one_source(flux[i], flux_err[i], mag0[i]) for i in range(ng)],
            dtype=float,
        )
        points = get_point_estimates_from_pdfs(pdfs)
        if return_pdfs:
            points["pdfs"] = pdfs
        return points


def shear_variant(comp: int, dg: float) -> str:
    """Name the shear variant a ``(comp, dg)`` estimator call belongs to.

    ``measure_shear`` evaluates the photo-z three times per component: once
    unsheared for the nominal measurement, and once at each of +/-dg for the
    selection response.  This is the single place that names them, so a cache
    writer and a cache reader cannot disagree.

    Returns ``"noshear"``, or e.g. ``"1p"``/``"1m"`` for component 1.
    """
    if dg == 0.0:
        return "noshear"
    return f"{int(comp)}{'p' if dg > 0 else 'm'}"


class cachedEstimator(zEstimator):
    """Serve precomputed point estimates instead of running a photo-z model.

    The photo-z is a per-row function of the colors alone: the magnitude, |e|
    and width cuts decide *which* rows are evaluated, never what value a row
    gets.  So the estimates can be computed once for every row and reused
    across any number of cut choices, which turns a model-inference-bound
    sweep into an array-indexing one.

    This is a drop-in for ``flexzboostEstimator``/``bpzEstimator``: it
    implements the same ``get_z`` contract, so the inherited ``get_zsel`` --
    and therefore ``measure_shear`` and ``ShearEstimator`` -- need no changes.

    Parameters
    ----------
    table : np.ndarray
        Structured array with one row per catalog row, holding columns named
        ``f"{point}_{variant}"`` (e.g. ``zmode_noshear``, ``z025_1p``) for
        every point estimate and every variant that will be requested.
    id_column : str
        Column of ``src`` holding each row's index into ``table``.  The
        measurement passes masked subsets of ``src`` to the estimator, so the
        catalog must carry this column for the rows to be identifiable; it
        survives the masking and indexes straight back into ``table``.

    Notes
    -----
    Store the cached values in **float64**.  A redshift grid often lands
    exactly on the bin bounds used by ``np.digitize(..., right=False)``, which
    tests equality; rounding to float32 can flip that test and silently move
    galaxies into a neighbouring redshift bin.
    """

    def __init__(self, table: np.ndarray, *, id_column: str = "row_id",
                 noshear_key: str = "noshear"):
        if table.dtype.names is None:
            raise TypeError("cachedEstimator needs a structured array")
        self.table = table
        self.id_column = id_column
        # writers disagree on what to call the unsheared variant: this module's
        # shear_variant() says "noshear", while xlens.processor.photoz writes
        # "0".  Name it rather than guess.
        self.noshear_key = noshear_key

    def get_z(
        self,
        src: np.ndarray,
        *,
        comp: int = 1,
        dg: float = 0.0,
        **kwargs,
    ) -> dict:
        """Point estimates for the rows of ``src``, looked up by id_column.

        Every keyword the real estimators take (mag_zero, flux_name, bands,
        ...) is accepted and ignored: those shaped the cached values when they
        were written, and are recorded alongside the cache rather than
        re-applied here.
        """
        names = self.table.dtype.names
        if src.dtype.names is None or self.id_column not in src.dtype.names:
            raise KeyError(
                f"cachedEstimator needs an {self.id_column!r} column on the "
                "catalog to identify rows; add one when the catalog is read"
            )
        key = shear_variant(comp, dg)
        if key == "noshear":
            key = self.noshear_key
        want = [n[: -(len(key) + 1)] for n in names if n.endswith(f"_{key}")]
        if not want:
            have = sorted({n.rsplit("_", 1)[-1] for n in names})
            raise KeyError(
                f"no cached columns for variant {key!r} (cache has {have}); "
                "the cache was written for a different --comp/--dg"
            )
        idx = src[self.id_column]
        if len(idx) and int(np.max(idx)) >= len(self.table):
            raise IndexError(
                f"{self.id_column} reaches {int(np.max(idx))} but the cache "
                f"has {len(self.table)} rows -- cache and catalog disagree"
            )
        return {p: self.table[f"{p}_{key}"][idx] for p in want}
