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
"""Detections duplicated across cell and patch boundaries.

AnaCal accepts a peak only inside a cell's inner region, and the inner
regions tile the patch, so one cell never reports a source twice.  Two
NEIGHBOURING cells can: each prepares its own image (its own PSF, band
weights and Fourier-space smoothing of its own cutout), so for a source
sitting on the shared inner boundary the brightest pixel can be the last
inner pixel of one cell and the first inner pixel of the next.  Both
cells then keep it, one pixel apart.  The same happens across patch
inner boundaries.  A cut on the detection pixel cannot remove these --
each copy is inside its own inner region -- so they are removed as
pairs, after the cells (or patches) are put together.
"""

import numpy as np
from numpy.typing import NDArray

__all__ = ["MAX_DUPLICATE_RADIUS_PIX", "duplicate_detection_mask"]

# The detection requires a peak to be the strict maximum within this many
# pixels, so two sources of ONE cell are never closer than it.  A
# duplicate radius must stay below it, or real neighbours would be merged.
MAX_DUPLICATE_RADIUS_PIX = 5.0


def duplicate_detection_mask(
    x: NDArray,
    y: NDArray,
    radius: float,
    candidates: NDArray | None = None,
) -> NDArray:
    """Rows that duplicate another row's detection.

    Rows whose positions lie within ``radius`` of each other are linked;
    every group of linked rows keeps ONE row, the one with the smallest
    ``(y, x)`` (ties: the earliest row), and the others are flagged.  The
    choice uses positions only -- no flux, no shape -- so it cannot act
    as a shear-dependent selection, and it does not depend on row order
    unless two rows share a position.

    Parameters
    ----------
    x, y : array
        Detection positions (``x1_det``, ``x2_det``), any common unit.
    radius : float
        Link radius in the unit of ``x`` and ``y``; ``<= 0`` flags nothing.
    candidates : array of bool, optional
        Only these rows are considered (and can be flagged).  Rows about
        to be dropped for another reason must be excluded here, or a
        source could lose both of its copies.

    Returns
    -------
    array of bool
        True for the rows to drop.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    drop = np.zeros(len(x), dtype=bool)
    if radius <= 0.0 or len(x) < 2:
        return drop
    rows = np.arange(len(x)) if candidates is None else np.flatnonzero(candidates)
    if len(rows) < 2:
        return drop
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(np.column_stack([x[rows], y[rows]])).query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0:
        return drop
    n = len(rows)
    _, label = connected_components(
        coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
        directed=False,
    )
    linked = np.unique(pairs)
    order = linked[np.lexsort((rows[linked], x[rows[linked]], y[rows[linked]], label[linked]))]
    first = np.r_[True, label[order][1:] != label[order][:-1]]
    drop[rows[order[~first]]] = True
    return drop
