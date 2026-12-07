#
# Copyright 2026 Universidad Complutense de Madrid
#
# This file is part of FRIDA DRP
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

"""Compute the mapping from slice traces and an arc image."""

import argparse
from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from astropy.visualization import ZScaleInterval
import logging
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from rich_argparse import RichHelpFormatter
import teareduce as tea
import uuid

from numina.array.display.polfit_residuals import polfit_residuals
from numina.array.distortion import NMAX_ORDER
from numina.array.distortion import compute_distortion
from numina.array.distortion import fmap
from numina.array.distortion import ncoef_fmap
from numina.array.distortion import rectify2d
from numina.instrument.simulation.ifu.compute_image3d_ifu_from_rss_method1 import compute_image3d_ifu_from_rss_method1
from numina.tools.initialize_script_with_args import NuminaScriptDefinition

from fridadrp.core import FRIDA_NAXIS1_HAWAII
from fridadrp.core import FRIDA_NAXIS1_HAWAII_FIRST_USEFUL_PIXEL
from fridadrp.core import FRIDA_NAXIS1_HAWAII_LAST_USEFUL_PIXEL
from fridadrp.core import FRIDA_NAXIS1_IFU
from fridadrp.core import FRIDA_NAXIS2_IFU
from fridadrp.core import FRIDA_NAXIS2_HAWAII
from fridadrp.core import FRIDA_NSLICES
from fridadrp.core import FRIDA_OVERSAMPLING_SLICE_WIDTH
from fridadrp.core import sliceid_from_sliceindex
from fridadrp.core import sliceindex_from_sliceid
from fridadrp.core import slicenum_list_from_slice_lists
from fridadrp.tools.check_plot_limits import check_plot_limits
from fridadrp.tools.overplot_slice_boundary_polynomials import interactive_image_display
from fridadrp.tools.overplot_slice_boundary_polynomials import plot_fitted_boundary_polynomials
from fridadrp.tools.overplot_slice_boundary_polynomials import plot_traces
from fridadrp.tools.overplot_slice_boundary_polynomials import polynomial_from_voffset
from fridadrp.tools.read_arc_lines import read_arc_lines
from fridadrp.tools.read_slice_boundary_polynomials import read_slice_boundary_polynomials
from fridadrp.tools.read_slice_trace_polynomials import read_slice_trace_polynomials

# Fraction of the central rows of each slice of the rectified image employed
# to compute the median spectrum of the slice
FRACTION_ROWS_SLICE_SPECTRA = 0.5


def plot_arc_lines(ax, list_arc_line_tables, color="red", markersize=2):
    """Overplot the positions of the detected arc lines on the given axes

    The positions are taken from the columns 'x_peak' (0-based array index
    along NAXIS1) and 'row_index' (0-based array index along NAXIS2) of the
    tables, so the axes must use 0-based array indices.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to plot the arc lines.
    list_arc_line_tables : list of astropy.table.Table or None
        Tables with the arc line detections of each slice, as returned by
        read_arc_lines. None elements and empty tables are ignored.
    color : str, optional
        Color of the markers.
    markersize : float, optional
        Size of the markers.

    Returns
    -------
    line : matplotlib.lines.Line2D or None
        The line with all the plotted points, or None if there are no
        detections to plot.
    """
    list_tables = [table for table in list_arc_line_tables if table is not None and len(table) > 0]
    if len(list_tables) == 0:
        return None
    # A single Line2D with the points of all the slices
    x_peak = np.concatenate([np.asarray(table["x_peak"], dtype=float) for table in list_tables])
    row_index = np.concatenate([np.asarray(table["row_index"], dtype=float) for table in list_tables])
    (line,) = ax.plot(x_peak, row_index, color=color, marker=".", markersize=markersize, linestyle="none")
    return line


def fit_arc_line_polynomials(arc_line_table, deg):
    """Fit a polynomial to each arc line of a slice

    Since the arc lines run along NAXIS2 within each slice, the fitted
    polynomial gives the position of the line along NAXIS1 ('x_peak',
    0-based array index) as a function of the position along NAXIS2
    ('row_index', 0-based array index). Note that this is the opposite
    of the slice boundary and trace polynomials. The polynomial is
    returned in the unscaled numpy.polynomial.Polynomial basis.

    Parameters
    ----------
    arc_line_table : astropy.table.Table
        Table with the arc line detections of a single slice, as returned
        by read_arc_lines, with the columns 'feature_id', 'row_index' and
        'x_peak'. Each arc line is identified by its 'feature_id'.
    deg : int
        Degree of the polynomial fitted to each arc line.

    Returns
    -------
    list_arc_line_fits : list of dict
        One dictionary for each fitted arc line, with the keys:
        'feature_id' (int), 'poly' (numpy.polynomial.Polynomial),
        'row_min' and 'row_max' (float, range of row_index of the fitted
        points), 'npoints' (int, number of fitted points) and 'rms'
        (float, rms of the residuals, in pixels along NAXIS1). Arc lines
        with fewer than deg + 1 points with finite x_peak are skipped.
    """
    logger = logging.getLogger(__name__)

    feature_id = np.asarray(arc_line_table["feature_id"])
    row_index = np.asarray(arc_line_table["row_index"], dtype=float)
    x_peak = np.asarray(arc_line_table["x_peak"], dtype=float)

    list_arc_line_fits = []
    for fid in np.unique(feature_id):
        mask = (feature_id == fid) & np.isfinite(x_peak)
        npoints = int(np.sum(mask))
        if npoints < deg + 1:
            logger.debug(f"Arc line {fid} has {npoints} valid points (< deg + 1 = {deg + 1}). Skipping it.")
            continue
        poly, residuals = polfit_residuals(
            x=row_index[mask],
            y=x_peak[mask],
            deg=deg,
            xlabel="row_index (0-based array index along NAXIS2)",
            ylabel="x_peak (0-based array index along NAXIS1)",
            title=f"Arc line {fid}",
            debugplot=0,
        )
        list_arc_line_fits.append(
            dict(
                feature_id=int(fid),
                poly=poly,
                row_min=float(np.min(row_index[mask])),
                row_max=float(np.max(row_index[mask])),
                npoints=npoints,
                rms=float(np.sqrt(np.mean(residuals**2))),
            )
        )

    return list_arc_line_fits


def plot_arc_line_polynomials(ax, list_arc_line_fits, color="yellow", linewidth=1):
    """Overplot the polynomials fitted to the arc lines on the given axes

    Each polynomial is evaluated within the range of row_index of its
    fitted points. The axes must use 0-based array indices.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to plot the polynomials.
    list_arc_line_fits : list of dict
        Fitted arc lines, as returned by fit_arc_line_polynomials.
    color : str, optional
        Color of the lines.
    linewidth : float, optional
        Width of the lines.

    Returns
    -------
    list_lines : list of matplotlib.lines.Line2D
        One line for each fitted arc line.
    """
    list_lines = []
    for arc_line_fit in list_arc_line_fits:
        # the polynomial gives the NAXIS1 position as a function of the NAXIS2 position
        ydum = np.linspace(arc_line_fit["row_min"], arc_line_fit["row_max"], 100)
        (line,) = ax.plot(arc_line_fit["poly"](ydum), ydum, color=color, linewidth=linewidth)
        list_lines.append(line)
    return list_lines


def compute_reference_points(list_arc_line_fits, poly_left, poly_right, list_poly_traces, maxiter=50, tol=1e-10):
    """Compute the intersections of the arc lines with the boundaries and traces of a slice

    Each arc line is described by x = P(y), and each slice boundary or
    trace by y = Q(x), where x and y are 0-based array indices along
    NAXIS1 and NAXIS2, respectively. Their intersection is the solution
    of y = Q(P(y)), computed with the fixed-point iteration
    y_{k+1} = Q(P(y_k)), starting at y_0 = Q(P(y_mid)), where y_mid is
    the centre of the row range of the arc line.

    The iteration converges because both curves are nearly perpendicular:
    the convergence factor |dQ/dx * dP/dy| is the product of two small
    slopes, so a few iterations are enough to reach the tolerance.

    Parameters
    ----------
    list_arc_line_fits : list of dict
        Fitted arc lines of the slice, as returned by fit_arc_line_polynomials.
    poly_left : numpy.polynomial.Polynomial or None
        Left (lower) boundary polynomial of the slice. Skipped if None.
    poly_right : numpy.polynomial.Polynomial or None
        Right (upper) boundary polynomial of the slice. Skipped if None.
    list_poly_traces : list of numpy.polynomial.Polynomial
        Trace polynomials of the slice, in the order of the traces file.
    maxiter : int, optional
        Maximum number of iterations.
    tol : float, optional
        Convergence tolerance (pixels): the iteration stops when the
        change in y is smaller than this value.

    Returns
    -------
    reference_points : astropy.table.Table
        One row for each pair (arc line, curve), with the columns:
        'feature_id' (arc line), 'curve_index' (0 = left boundary,
        1 to N = traces, N + 1 = right boundary, where N is the number
        of traces), 'curve_type' ('left', 'trace' or 'right'), 'x' and
        'y' (intersection, 0-based array indices along NAXIS1 and NAXIS2;
        NaN if the iteration did not converge), 'niter' (number of
        iterations), 'converged' (bool) and 'extrapolation' (distance, in
        pixels along NAXIS2, of the intersection outside the row range
        employed to fit the arc line; 0 if it is inside).
    """
    # Curves ordered along NAXIS2: (curve_index, curve_type, polynomial)
    list_curves = []
    if poly_left is not None:
        list_curves.append((0, "left", poly_left))
    for itrace, poly_trace in enumerate(list_poly_traces):
        if poly_trace is not None:
            list_curves.append((itrace + 1, "trace", poly_trace))
    if poly_right is not None:
        list_curves.append((len(list_poly_traces) + 1, "right", poly_right))
    ncurves = len(list_curves)
    curve_index = np.array([curve[0] for curve in list_curves], dtype=int)
    curve_type = np.array([curve[1] for curve in list_curves], dtype="U5")

    def evaluate_curves(x):
        # y = Q_j(x_j) for every curve j
        return np.array([poly(xj) for (_, _, poly), xj in zip(list_curves, x)], dtype=float)

    columns = {
        "feature_id": [],
        "curve_index": [],
        "curve_type": [],
        "x": [],
        "y": [],
        "niter": [],
        "converged": [],
        "extrapolation": [],
    }
    for arc_line_fit in list_arc_line_fits:
        poly_arc = arc_line_fit["poly"]
        row_min, row_max = arc_line_fit["row_min"], arc_line_fit["row_max"]
        # Iterate simultaneously for all the curves of the slice
        y_mid = 0.5 * (row_min + row_max)
        y = evaluate_curves(np.full(ncurves, poly_arc(y_mid)))
        niter = np.zeros(ncurves, dtype=int)
        converged = np.zeros(ncurves, dtype=bool)
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(1, maxiter + 1):
                active = ~converged
                if not np.any(active):
                    break
                y_new = evaluate_curves(poly_arc(y))
                delta = np.abs(y_new - y)
                y = np.where(active, y_new, y)  # converged points are kept fixed
                niter[active] = k
                converged |= active & (delta < tol)
            x = poly_arc(y)
        x[~converged] = np.nan
        y[~converged] = np.nan
        # Distance outside the row range of the fitted arc line (NaN for not converged points)
        extrapolation = np.maximum(np.maximum(row_min - y, y - row_max), 0.0)
        extrapolation[~converged] = np.nan
        columns["feature_id"].append(np.full(ncurves, arc_line_fit["feature_id"], dtype=int))
        columns["curve_index"].append(curve_index)
        columns["curve_type"].append(curve_type)
        columns["x"].append(x)
        columns["y"].append(y)
        columns["niter"].append(niter)
        columns["converged"].append(converged)
        columns["extrapolation"].append(extrapolation)

    dtypes = dict(
        feature_id=int,
        curve_index=int,
        curve_type="U5",
        x=float,
        y=float,
        niter=int,
        converged=bool,
        extrapolation=float,
    )
    reference_points = Table(
        {
            name: np.concatenate(values) if len(values) > 0 else np.array([], dtype=dtypes[name])
            for name, values in columns.items()
        }
    )
    for colname in ["x", "y", "extrapolation"]:
        reference_points[colname].unit = u.pix
    return reference_points


def plot_reference_points(ax, list_reference_tables, color="C1", marker="o", markersize=6):
    """Overplot the reference points (converged intersections) on the given axes

    The axes must use 0-based array indices.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to plot the reference points.
    list_reference_tables : list of astropy.table.Table or None
        Reference points of each slice, as returned by
        compute_reference_points. None elements are ignored, and only
        the converged points are plotted.
    color : str, optional
        Color of the markers.
    marker : str, optional
        Marker style.
    markersize : float, optional
        Size of the markers.

    Returns
    -------
    line : matplotlib.lines.Line2D or None
        The line with all the plotted points, or None if there are no
        converged points to plot.
    """
    list_tables = [table[table["converged"]] for table in list_reference_tables if table is not None]
    list_tables = [table for table in list_tables if len(table) > 0]
    if len(list_tables) == 0:
        return None
    # A single Line2D with the points of all the slices
    x = np.concatenate([np.asarray(table["x"], dtype=float) for table in list_tables])
    y = np.concatenate([np.asarray(table["y"], dtype=float) for table in list_tables])
    (line,) = ax.plot(x, y, color=color, marker=marker, markersize=markersize, linestyle="none")
    return line


def fit_trace_positions(list_poly_left, list_poly_right, list_poly_traces_all_slices, trace_positions, xstep=8):
    """Fit the average relative position of the traces within the slices

    The position of each trace is measured as a fraction of the local
    slice width, f_k(x) = (T_k(x) - L(x)) / (R(x) - L(x)), where L, R and
    T_k are the left boundary, right boundary and trace polynomials
    (y = Q(x), 0-based array indices along NAXIS1 and NAXIS2). These
    fractions are modelled as f_k = alpha + delta * n_k, where n_k is the
    position of trace k in units of the trace spacing, alpha is the gap
    between the left boundary and the trace with n_k = 0, and delta is
    the trace spacing (both as fractions of the slice width). The
    parameters are fitted by linear least squares, evaluating the
    polynomials on a regular grid of columns within the useful region
    along NAXIS1, simultaneously for all the slices with both boundaries.

    Parameters
    ----------
    list_poly_left : list of numpy.polynomial.Polynomial or None
        Left (lower) boundary polynomial of each slice.
    list_poly_right : list of numpy.polynomial.Polynomial or None
        Right (upper) boundary polynomial of each slice.
    list_poly_traces_all_slices : list of list of numpy.polynomial.Polynomial
        Trace polynomials of each slice, in the order of the traces file.
    trace_positions : list of float
        Position n_k of each trace in units of the trace spacing.
    xstep : int, optional
        Step (pixels) of the grid of columns.

    Returns
    -------
    trace_fit : dict
        Dictionary with the keys: 'alpha', 'delta' and 'beta' (gap between
        the last trace and the right boundary, 1 - alpha - delta * max(n_k)),
        all as fractions of the slice width; 'nslices' (number of slices
        employed); 'alpha_slices' and 'delta_slices' (arrays with the values
        fitted to each slice separately, NaN for the slices not employed);
        'mean_residual_traces' (mean residual of each trace in the global
        fit) and 'rms' (rms of the residuals of the global fit).

    Raises
    ------
    ValueError
        If the number of traces of a slice is different from the number
        of trace positions, or if no slice has both boundaries.
    """
    logger = logging.getLogger(__name__)

    trace_positions = np.asarray(trace_positions, dtype=float)
    ntraces = len(trace_positions)
    # Columns within the useful region along NAXIS1 (0-based array indices)
    xcols = np.arange(
        FRIDA_NAXIS1_HAWAII_FIRST_USEFUL_PIXEL.value - 1,
        FRIDA_NAXIS1_HAWAII_LAST_USEFUL_PIXEL.value,
        xstep,
        dtype=float,
    )
    # Design matrix for a single column: f_k = alpha + delta * n_k
    design_matrix = np.column_stack([np.ones(ntraces), trace_positions])

    list_fractions = []  # one array (ntraces, ncolumns) per slice employed
    alpha_slices = np.full(FRIDA_NSLICES, np.nan)
    delta_slices = np.full(FRIDA_NSLICES, np.nan)
    for islice in range(FRIDA_NSLICES):
        list_poly_traces = list_poly_traces_all_slices[islice]
        if len(list_poly_traces) != ntraces:
            raise ValueError(
                f"Slice #{islice + 1} has {len(list_poly_traces)} traces, but {ntraces} trace positions "
                f"were given: {list(trace_positions)}"
            )
        poly_left, poly_right = list_poly_left[islice], list_poly_right[islice]
        if poly_left is None or poly_right is None:
            logger.debug(f"Slice #{islice + 1} has no boundary polynomials. Skipping it in fit_trace_positions.")
            continue
        yleft = poly_left(xcols)
        width = poly_right(xcols) - yleft
        fractions = np.array([(poly(xcols) - yleft) / width for poly in list_poly_traces])
        list_fractions.append(fractions)
        coef_slice = np.linalg.lstsq(np.repeat(design_matrix, xcols.size, axis=0), fractions.ravel(), rcond=None)[0]
        alpha_slices[islice], delta_slices[islice] = coef_slice

    nslices = len(list_fractions)
    if nslices == 0:
        raise ValueError("No slice with both boundary polynomials to fit the trace positions")
    fractions_all = np.concatenate(list_fractions, axis=1)  # (ntraces, nslices * ncolumns)
    alpha, delta = np.linalg.lstsq(
        np.repeat(design_matrix, fractions_all.shape[1], axis=0), fractions_all.ravel(), rcond=None
    )[0]
    residuals = fractions_all - (alpha + delta * trace_positions)[:, np.newaxis]

    return dict(
        alpha=float(alpha),
        delta=float(delta),
        beta=float(1.0 - alpha - delta * np.max(trace_positions)),
        nslices=nslices,
        alpha_slices=alpha_slices,
        delta_slices=delta_slices,
        mean_residual_traces=np.mean(residuals, axis=1),
        rms=float(np.sqrt(np.mean(residuals**2))),
    )


def rectified_y_of_curves(alpha, delta, trace_positions):
    """Rectified vertical coordinate of the slice boundaries and traces

    Each slice is rectified to exactly FRIDA_NAXIS2_IFU pixels along the
    vertical direction, using 0-based array indices: the left boundary
    corresponds to the lower edge of the first pixel (-0.5) and the
    right boundary to the upper edge of the last pixel
    (FRIDA_NAXIS2_IFU - 0.5).

    Parameters
    ----------
    alpha : float
        Gap between the left boundary and the trace with n_k = 0, as a
        fraction of the slice width (see fit_trace_positions).
    delta : float
        Trace spacing, as a fraction of the slice width.
    trace_positions : list of float
        Position n_k of each trace in units of the trace spacing.

    Returns
    -------
    y_rect_curves : numpy.ndarray
        Rectified vertical coordinate (0-based array index) of each curve,
        indexed by the curve_index of compute_reference_points (0 = left
        boundary, 1 to N = traces, N + 1 = right boundary).
    """
    nifu = FRIDA_NAXIS2_IFU.value
    fractions = np.concatenate([[0.0], alpha + delta * np.asarray(trace_positions, dtype=float), [1.0]])
    return -0.5 + nifu * fractions


def rectified_x_of_arc_lines(list_arc_line_fits, poly_left, poly_right):
    """Rectified horizontal coordinate of the arc lines of a slice

    Each arc line is assigned the position along NAXIS1 (0-based array
    index) of its intersection with the slice midline
    y = (L(x) + R(x)) / 2, computed with compute_reference_points.

    Parameters
    ----------
    list_arc_line_fits : list of dict
        Fitted arc lines of the slice, as returned by fit_arc_line_polynomials.
    poly_left : numpy.polynomial.Polynomial
        Left (lower) boundary polynomial of the slice.
    poly_right : numpy.polynomial.Polynomial
        Right (upper) boundary polynomial of the slice.

    Returns
    -------
    x_rect_arc_lines : dict
        Rectified horizontal coordinate of each arc line, with the
        feature_id as key (NaN if the intersection did not converge).
    """
    poly_midline = 0.5 * (poly_left + poly_right)
    table = compute_reference_points(list_arc_line_fits, None, None, [poly_midline])
    return {int(fid): float(x) for fid, x in zip(table["feature_id"], np.asarray(table["x"], dtype=float))}


def fit_slice_fmap(reference_points, x_rect_arc_lines, y_rect_curves, order_fmap):
    """Fit the 2D polynomial transformation of a slice

    The transformation, computed with numina.array.distortion.compute_distortion,
    gives the position in the detector (x_orig, y_orig) as a function of
    the position in the rectified slice (x_rect, y_rect), all of them
    0-based array indices. The reference points are the converged
    intersections of the arc lines with the boundaries and traces: each
    arc line is mapped to a constant x_rect and each curve to a constant
    y_rect.

    Parameters
    ----------
    reference_points : astropy.table.Table
        Reference points of the slice, as returned by compute_reference_points.
    x_rect_arc_lines : dict
        Rectified horizontal coordinate of each arc line (feature_id as
        key), as returned by rectified_x_of_arc_lines.
    y_rect_curves : numpy.ndarray
        Rectified vertical coordinate of each curve (indexed by
        curve_index), as returned by rectified_y_of_curves.
    order_fmap : int
        Order of the 2D polynomial transformation.

    Returns
    -------
    fmap_fit : dict or None
        Dictionary with the keys: 'order', 'aij', 'bij' (coefficients of
        the transformation, see numina.array.distortion.fmap), 'npoints'
        (number of fitted points), 'rms_x' and 'rms_y' (rms of the residuals,
        in pixels), 'x_rect' (rectified horizontal coordinate of each fitted
        arc line), 'y_rect' (rectified vertical coordinate of each curve
        with fitted points), and the arrays 'x_orig', 'y_orig', 'x_rect_points'
        and 'y_rect_points' with the fitted points. None if there are not
        enough points or arc lines to fit the transformation.
    """
    logger = logging.getLogger(__name__)

    feature_id = np.asarray(reference_points["feature_id"], dtype=int)
    curve_index = np.asarray(reference_points["curve_index"], dtype=int)
    x_rect = np.array([x_rect_arc_lines.get(int(fid), np.nan) for fid in feature_id], dtype=float)
    mask = np.asarray(reference_points["converged"], dtype=bool) & np.isfinite(x_rect)
    npoints = int(np.sum(mask))
    nlines = len(np.unique(feature_id[mask]))
    ncurves = len(np.unique(curve_index[mask]))
    # The system is singular with fewer distinct values than order + 1 in any direction
    if npoints < ncoef_fmap(order_fmap) or nlines < order_fmap + 1 or ncurves < order_fmap + 1:
        logger.debug(
            f"Not enough points ({npoints}), arc lines ({nlines}) or curves ({ncurves}) "
            f"to fit a 2D polynomial of order {order_fmap}"
        )
        return None

    x_orig = np.asarray(reference_points["x"], dtype=float)[mask]
    y_orig = np.asarray(reference_points["y"], dtype=float)[mask]
    x_rect_points = x_rect[mask]
    y_rect_points = np.asarray(y_rect_curves, dtype=float)[curve_index[mask]]
    aij, bij = compute_distortion(
        x_orig=x_orig,
        y_orig=y_orig,
        x_rect=x_rect_points,
        y_rect=y_rect_points,
        order=order_fmap,
        debugplot=0,
    )
    x_pred, y_pred = fmap(order_fmap, aij, bij, x_rect_points, y_rect_points)

    fitted_lines = np.unique(feature_id[mask])
    fitted_curves = np.unique(curve_index[mask])
    return dict(
        order=order_fmap,
        aij=aij,
        bij=bij,
        npoints=npoints,
        rms_x=float(np.sqrt(np.mean((x_pred - x_orig) ** 2))),
        rms_y=float(np.sqrt(np.mean((y_pred - y_orig) ** 2))),
        x_rect=np.array([x_rect_arc_lines[int(fid)] for fid in fitted_lines]),
        y_rect=np.asarray(y_rect_curves, dtype=float)[fitted_curves],
        x_orig=x_orig,
        y_orig=y_orig,
        x_rect_points=x_rect_points,
        y_rect_points=y_rect_points,
    )


def plot_fmap_prediction(ax, list_fmap_fits, color="magenta", marker="x", markersize=6, linewidth=1):
    """Overplot the prediction of the 2D polynomial transformation of each slice

    The predicted positions of the reference points are plotted with
    markers, and the predicted arc lines (x_rect = constant, along the
    full height of the rectified slice) and boundaries and traces
    (y_rect = constant, along the full width of the detector) with dashed
    lines. The axes must use 0-based array indices.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to plot the prediction.
    list_fmap_fits : list of dict or None
        2D polynomial transformation of each slice, as returned by
        fit_slice_fmap. None elements are ignored.
    color : str, optional
        Color of the markers and lines.
    marker : str, optional
        Marker style of the predicted reference points.
    markersize : float, optional
        Size of the markers.
    linewidth : float, optional
        Width of the lines.

    Returns
    -------
    list_lines : list of matplotlib.lines.Line2D
        The created lines: first the predicted reference points of all the
        slices (a single line), then the dashed lines. Empty if there is
        nothing to plot.
    """
    list_fits = [fmap_fit for fmap_fit in list_fmap_fits if fmap_fit is not None]
    if len(list_fits) == 0:
        return []

    list_lines = []
    # Predicted reference points of all the slices in a single Line2D
    xy_pred = [
        fmap(fmap_fit["order"], fmap_fit["aij"], fmap_fit["bij"], fmap_fit["x_rect_points"], fmap_fit["y_rect_points"])
        for fmap_fit in list_fits
    ]
    x_pred = np.concatenate([xy[0] for xy in xy_pred])
    y_pred = np.concatenate([xy[1] for xy in xy_pred])
    (line,) = ax.plot(x_pred, y_pred, color=color, marker=marker, markersize=markersize, linestyle="none")
    list_lines.append(line)

    # Predicted grid (0-based array indices in the rectified slice)
    y_rect_full = np.linspace(-0.5, FRIDA_NAXIS2_IFU.value - 0.5, 50)
    x_rect_full = np.linspace(-0.5, FRIDA_NAXIS1_HAWAII.value - 0.5, 200)
    for fmap_fit in list_fits:
        order, aij, bij = fmap_fit["order"], fmap_fit["aij"], fmap_fit["bij"]
        for x_rect in fmap_fit["x_rect"]:
            xdum, ydum = fmap(order, aij, bij, np.full_like(y_rect_full, x_rect), y_rect_full)
            (line,) = ax.plot(xdum, ydum, color=color, linestyle="--", linewidth=linewidth)
            list_lines.append(line)
        for y_rect in fmap_fit["y_rect"]:
            xdum, ydum = fmap(order, aij, bij, x_rect_full, np.full_like(x_rect_full, y_rect))
            (line,) = ax.plot(xdum, ydum, color=color, linestyle="--", linewidth=linewidth)
            list_lines.append(line)
    return list_lines


def rectify_slices(image2d, list_fmap_fits, resampling=2):
    """Rectify the slices with their 2D polynomial transformations

    Each slice with a fitted transformation is rectified with
    numina.array.distortion.rectify2d to FRIDA_NAXIS2_IFU rows and
    FRIDA_NAXIS1_HAWAII columns, and stored in the output image in the
    order of the slice number (slice index islice occupies the rows
    islice * FRIDA_NAXIS2_IFU to (islice + 1) * FRIDA_NAXIS2_IFU - 1,
    0-based). The first row of each slice corresponds to its left (lower)
    boundary. The transformations use 0-based array indices in both the
    rectified slice and the detector, which is the convention expected
    by rectify2d.

    Parameters
    ----------
    image2d : numpy.ndarray
        Detector image to be rectified.
    list_fmap_fits : list of dict or None
        2D polynomial transformation of each slice, as returned by
        fit_slice_fmap. The rows of the slices with None are set to NaN.
    resampling : int, optional
        Resampling method of rectify2d: 1 = nearest neighbour, 2 = flux
        preserving interpolation (default). With resampling 2, NaN pixels
        in the input image propagate to the rectified pixels whose
        footprint bounding box includes them.

    Returns
    -------
    rectified_image : numpy.ndarray
        Rectified image, with shape (FRIDA_NAXIS2_IFU * FRIDA_NSLICES,
        FRIDA_NAXIS1_HAWAII).
    """
    nifu = FRIDA_NAXIS2_IFU.value
    naxis1 = FRIDA_NAXIS1_HAWAII.value
    rectified_image = np.full((nifu * FRIDA_NSLICES, naxis1), np.nan)
    image2d = np.asarray(image2d, dtype=float)  # rectify2d requires float64 data
    for islice, fmap_fit in enumerate(list_fmap_fits):
        if fmap_fit is None:
            continue
        rectified_image[islice * nifu : (islice + 1) * nifu, :] = rectify2d(
            image2d,
            fmap_fit["aij"],
            fmap_fit["bij"],
            resampling=resampling,
            naxis1out=naxis1,
            naxis2out=nifu,
        )
    return rectified_image


def extract_slice_spectra(rectified_image, fraction=0.5):
    """Extract the median spectrum of each slice of the rectified image

    The spectrum of each slice is the median, column by column, of the
    central rows of the slice in the rectified image, which helps to
    remove defective pixels. The central rows are the
    round(fraction * FRIDA_NAXIS2_IFU) rows centred within the
    FRIDA_NAXIS2_IFU rows of the slice (for FRIDA_NAXIS2_IFU = 64 and
    fraction = 0.5, the rows 16 to 47 of each slice, 0-based).

    Parameters
    ----------
    rectified_image : numpy.ndarray
        Rectified image, as returned by rectify_slices, with shape
        (FRIDA_NAXIS2_IFU * FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII).
    fraction : float, optional
        Fraction of the rows of each slice employed (default: 0.5).

    Returns
    -------
    slice_spectra : numpy.ndarray
        Spectra of the slices, with shape (FRIDA_NSLICES,
        FRIDA_NAXIS1_HAWAII); row islice corresponds to the slice index
        islice (slice number islice + 1). NaN values in the rectified
        image are ignored; the columns with only NaN values (e.g. all the
        columns of the slices not rectified) are NaN.

    Raises
    ------
    ValueError
        If the shape of rectified_image is not the expected one, or if
        fraction is not in the interval (0, 1].
    """
    nifu = FRIDA_NAXIS2_IFU.value
    naxis1 = FRIDA_NAXIS1_HAWAII.value
    rectified_image = np.asarray(rectified_image, dtype=float)
    if rectified_image.shape != (nifu * FRIDA_NSLICES, naxis1):
        raise ValueError(
            f"Unexpected shape of rectified_image: {rectified_image.shape}. "
            f"Expected value is {(nifu * FRIDA_NSLICES, naxis1)}."
        )
    if not 0 < fraction <= 1:
        raise ValueError(f"{fraction=} must be in the interval (0, 1]")

    # Central rows of each slice (0-based, relative to the first row of the slice)
    nrows = max(1, int(round(fraction * nifu)))
    i1 = (nifu - nrows) // 2
    i2 = i1 + nrows
    # Array with shape (FRIDA_NSLICES, nrows, naxis1) with the central rows of each slice
    central_rows = rectified_image.reshape(FRIDA_NSLICES, nifu, naxis1)[:, i1:i2, :]
    slice_spectra = np.full((FRIDA_NSLICES, naxis1), np.nan)
    # Columns with at least one finite value (np.nanmedian warns about all-NaN columns)
    valid = np.any(np.isfinite(central_rows), axis=1)
    for islice in range(FRIDA_NSLICES):
        if np.any(valid[islice]):
            slice_spectra[islice, valid[islice]] = np.nanmedian(central_rows[islice][:, valid[islice]], axis=0)
    return slice_spectra


def compute_fmap_from_traces_arc(
    arc_image,
    arc_lines,
    traces_file,
    voffset=[0.0],
    show_sliceid=False,
    xlim=None,
    ylim=None,
    vlim=None,
    deg=2,
    order_fmap=3,
    trace_positions=[0, 1, 2, 3, 4, 6],
    resampling=2,
    slicenum_list=[0],
    sliceid_list=[0],
):
    """Compute the mapping from slice traces and an arc image.

    For each selected slice, a 2D polynomial transformation (computed
    with numina.array.distortion.compute_distortion) maps the rectified
    slice, with FRIDA_NAXIS1_HAWAII pixels along the horizontal direction
    and FRIDA_NAXIS2_IFU pixels along the vertical direction, to the
    detector. The reference points are the intersections of the arc lines
    with the slice boundaries and traces: each arc line is mapped to a
    vertical line in the rectified slice (located at the position of its
    intersection with the slice midline), and each boundary and trace to
    a horizontal line (the boundaries at the edges of the rectified slice,
    and the traces at their average relative position within the slices,
    see fit_trace_positions). The transformations are then employed to
    rectify the arc image (see rectify_slices), which is displayed after
    closing the window with the arc image.

    Parameters
    ----------
    arc_image : str
        Path to the arc image file.
    arc_lines : str
        Path to the file with arc lines found by fridadrp-find_arc_lines.
        Their positions are overplotted on the arc image (without applying
        voffset, since they are measured positions in the image).
    traces_file : str
        Path to the file with the slice trace polynomials.
    voffset : list[float], optional
        Vertical offset to apply to the slice boundaries (default: 0.0 pixels; + upward, - downward).
        If more than one value is provided, a polynomial of degree len(voffset)-1 will be fitted
        to the offsets and applied to the slice boundaries.
    show_sliceid : bool, optional
        Whether to overplot slice IDs (default: False).
    xlim : list[float], optional
        X-axis limits for the plot (xmin, xmax); array indices (1-based along NAXIS1 axis).
    ylim : list[float], optional
        Y-axis limits for the plot (ymin, ymax); array indices (1-based along NAXIS2 axis).
    vlim : list[float], optional
        Background and foreground limits (vmin, vmax).
    deg : int, optional
        Degree of the polynomial fitted to each arc line (default: 2).
        The polynomial gives the position along NAXIS1 as a function of
        the position along NAXIS2 (0-based array indices).
    order_fmap : int, optional
        Order of the 2D polynomial transformation of each slice
        (default: 3; from 1 to numina.array.distortion.NMAX_ORDER).
    trace_positions : list of float, optional
        Position of each trace within the slice in units of the trace
        spacing, in strictly increasing order (default: [0, 1, 2, 3, 4, 6],
        i.e. equidistant traces except the last one, at twice the spacing).
        Its length must be the number of traces per slice.
    resampling : int, optional
        Resampling method employed to rectify the slices: 1 = nearest
        neighbour, 2 = flux preserving interpolation (default).
    slicenum_list : list of int, optional
        List of slice numbers to process (1-based). If [0], all slices
        will be processed. This parameter is mutually exclusive with `sliceid_list`.
    sliceid_list : list of int, optional
        List of slice IDs to process (1-based). If [0], all slices
        will be processed. This parameter is mutually exclusive with `slicenum_list`.

    Returns
    -------
    rectified_image : numpy.ndarray
        Rectified arc image, with shape (FRIDA_NAXIS2_IFU * FRIDA_NSLICES,
        FRIDA_NAXIS1_HAWAII), with the slices in the order of the slice
        number. The rows of the slices not rectified are NaN.
    slice_spectra : numpy.ndarray
        Median spectrum of the central rows (fraction
        FRACTION_ROWS_SLICE_SPECTRA) of each slice in the rectified image,
        with shape (FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII) (see
        extract_slice_spectra).

    Raises
    ------
    ValueError
        If xlim, ylim or vlim are not None and do not contain two finite
        and different numbers, if vlim[0] >= vlim[1], if deg is negative,
        if order_fmap is out of range, if trace_positions is not strictly
        increasing or does not match the number of traces per slice, if
        resampling is not 1 or 2, or if slicenum_list and sliceid_list
        are not valid.
    """
    logger = logging.getLogger(__name__)

    # Check the input parameters before reading any file
    check_plot_limits(xlim, "xlim")
    check_plot_limits(ylim, "ylim")
    check_plot_limits(vlim, "vlim", require_increasing=True)
    if deg < 0:
        raise ValueError(f"{deg=} must be non-negative")
    if order_fmap < 1 or order_fmap > NMAX_ORDER:
        raise ValueError(f"{order_fmap=} must be in the range [1, {NMAX_ORDER}]")
    trace_positions = np.asarray(trace_positions, dtype=float)
    if trace_positions.ndim != 1 or trace_positions.size < 2 or np.any(np.diff(trace_positions) <= 0):
        raise ValueError(f"trace_positions={list(trace_positions)} must contain at least two increasing values")
    if resampling not in (1, 2):
        raise ValueError(f"{resampling=} must be 1 (nearest neighbour) or 2 (flux preserving)")
    slicenum_to_process = slicenum_list_from_slice_lists(slicenum_list, sliceid_list)

    # Read the arc image
    with fits.open(arc_image) as hdulist:
        arc_data = hdulist[0].data

    # Determine the voffset polynomial if more than one value is provided
    poly_voffset = polynomial_from_voffset(voffset)

    # Read the slice trace polynomials
    list_poly_traces_all_slices = read_slice_trace_polynomials(traces_file)
    logger.info(
        f"Read {len(list_poly_traces_all_slices)} slices with {len(list_poly_traces_all_slices[0])} traces "
        f"per slice from \n[blue]{traces_file}[/blue]"
    )
    # Apply requested voffset to the slice trace polynomials
    for islice in range(FRIDA_NSLICES):
        for itrace in range(len(list_poly_traces_all_slices[islice])):
            if list_poly_traces_all_slices[islice][itrace] is not None:
                list_poly_traces_all_slices[islice][itrace] += poly_voffset

    # Read the slice boundary polynomials (also stored in the traces file)
    list_poly_left, list_poly_right, _ = read_slice_boundary_polynomials(traces_file)
    # Apply requested voffset to the slice boundary polynomials
    for islice in range(FRIDA_NSLICES):
        if list_poly_left[islice] is not None:
            list_poly_left[islice] += poly_voffset
        if list_poly_right[islice] is not None:
            list_poly_right[islice] += poly_voffset

    # Average relative position of the traces within the slices, and rectified vertical
    # coordinate (0-based array index) of the boundaries and traces in every slice
    trace_fit = fit_trace_positions(list_poly_left, list_poly_right, list_poly_traces_all_slices, trace_positions)
    nifu = FRIDA_NAXIS2_IFU.value
    logger.info(
        f"Relative trace positions fitted in {trace_fit['nslices']} slices (fractions of the slice width; "
        f"rectified pixels with {nifu} pixels per slice):\n"
        f"  alpha (left boundary -> first trace): {trace_fit['alpha']:.5f} ({nifu * trace_fit['alpha']:.3f} pix)\n"
        f"  delta (trace spacing):                {trace_fit['delta']:.5f} ({nifu * trace_fit['delta']:.3f} pix)\n"
        f"  beta  (last trace -> right boundary): {trace_fit['beta']:.5f} ({nifu * trace_fit['beta']:.3f} pix)\n"
        f"  rms of the residuals: {trace_fit['rms']:.5f} ({nifu * trace_fit['rms']:.3f} pix)\n"
        f"  mean residual of each trace (pix): {np.round(nifu * trace_fit['mean_residual_traces'], 3)}\n"
        f"  std of the per-slice alpha, delta (pix): {nifu * np.nanstd(trace_fit['alpha_slices']):.3f}, "
        f"{nifu * np.nanstd(trace_fit['delta_slices']):.3f}"
    )
    y_rect_curves = rectified_y_of_curves(trace_fit["alpha"], trace_fit["delta"], trace_positions)
    logger.debug(f"Rectified vertical coordinate of the boundaries and traces: {y_rect_curves}")

    # Read the arc line detections (0-based array indices). The voffset is not applied
    # to them: they are positions measured in the arc image, while voffset corrects
    # the boundary and trace polynomials.
    list_arc_line_tables = read_arc_lines(arc_lines)
    nslices_arc_lines = sum(table is not None for table in list_arc_line_tables)
    ndetections = sum(len(table) for table in list_arc_line_tables if table is not None)
    logger.info(f"Read {ndetections} arc line detections in {nslices_arc_lines} slices from\n[blue]{arc_lines}[/blue]")
    image_in_arc_lines = fits.getheader(arc_lines)["IMAGE"]
    if image_in_arc_lines != Path(arc_image).name:
        logger.warning(
            f"The arc lines were found in {image_in_arc_lines}, which is not the arc image {Path(arc_image).name}"
        )

    # Fit a polynomial to each arc line of the selected slices (x_peak as a function
    # of row_index, both 0-based array indices), and compute the reference points
    # (intersections of the arc lines with the slice boundaries and traces)
    list_arc_line_fits_all_slices = [None] * FRIDA_NSLICES
    list_reference_points_all_slices = [None] * FRIDA_NSLICES
    list_fmap_all_slices = [None] * FRIDA_NSLICES
    for islice in range(FRIDA_NSLICES):
        slicenum = islice + 1
        sliceid = sliceid_from_sliceindex(islice)
        if slicenum not in slicenum_to_process:
            continue
        arc_line_table = list_arc_line_tables[islice]
        if arc_line_table is None or len(arc_line_table) == 0:
            logger.warning(f"Slice #{slicenum:2d} (Slice ID: {sliceid:2d}) has no arc line detections. Skipping it.")
            continue
        list_arc_line_fits = fit_arc_line_polynomials(arc_line_table, deg)
        nlines = len(np.unique(arc_line_table["feature_id"]))
        logger.info(
            f"Slice #{slicenum:2d} (Slice ID: {sliceid:2d}): {len(list_arc_line_fits)} arc lines fitted "
            f"({nlines - len(list_arc_line_fits)} skipped)"
        )
        list_arc_line_fits_all_slices[islice] = list_arc_line_fits
        reference_points = compute_reference_points(
            list_arc_line_fits,
            list_poly_left[islice],
            list_poly_right[islice],
            list_poly_traces_all_slices[islice],
        )
        list_reference_points_all_slices[islice] = reference_points
        converged = np.asarray(reference_points["converged"])
        if np.any(converged):
            logger.info(
                f"Slice #{slicenum:2d} (Slice ID: {sliceid:2d}): {np.sum(converged)} reference points "
                f"(max. iterations: {np.max(reference_points['niter'][converged])}, "
                f"max. extrapolation: {np.max(reference_points['extrapolation'][converged]):.2f} pix)"
            )
        if np.any(~converged):
            logger.warning(
                f"Slice #{slicenum:2d} (Slice ID: {sliceid:2d}): {np.sum(~converged)} reference points "
                "did not converge"
            )
        # 2D polynomial transformation from the rectified slice to the detector
        if list_poly_left[islice] is None or list_poly_right[islice] is None:
            logger.warning(
                f"Slice #{slicenum:2d} (Slice ID: {sliceid:2d}) has no boundary polynomials. "
                "Skipping the 2D polynomial fit."
            )
            continue
        x_rect_arc_lines = rectified_x_of_arc_lines(list_arc_line_fits, list_poly_left[islice], list_poly_right[islice])
        fmap_fit = fit_slice_fmap(reference_points, x_rect_arc_lines, y_rect_curves, order_fmap)
        list_fmap_all_slices[islice] = fmap_fit
        if fmap_fit is None:
            logger.warning(
                f"Slice #{slicenum:2d} (Slice ID: {sliceid:2d}): not enough reference points to fit a "
                f"2D polynomial of order {order_fmap}"
            )
        else:
            logger.info(
                f"Slice #{slicenum:2d} (Slice ID: {sliceid:2d}): 2D polynomial of order {order_fmap} fitted to "
                f"{fmap_fit['npoints']} points (rms x: {fmap_fit['rms_x']:.3f} pix, rms y: {fmap_fit['rms_y']:.3f} pix)"
            )

    # Rectify the slices with their 2D polynomial transformations
    rectified_image = rectify_slices(arc_data, list_fmap_all_slices, resampling)
    nrectified = sum(fmap_fit is not None for fmap_fit in list_fmap_all_slices)
    logger.info(
        f"{nrectified} slices rectified (resampling={resampling}) into an image with "
        f"{rectified_image.shape[0]} rows and {rectified_image.shape[1]} columns"
    )

    # Median spectrum of the central rows of each slice
    slice_spectra = extract_slice_spectra(rectified_image, fraction=FRACTION_ROWS_SLICE_SPECTRA)

    # Plot the arc image and overplot the slice boundaries
    title = f"Image: {Path(arc_image).name}"
    title += f"\nSlice trace polynomials: {Path(traces_file).name}"
    if vlim is not None:
        vmin, vmax = vlim
    else:
        vmin, vmax = ZScaleInterval().get_limits(arc_data)
    fig, ax = plt.subplots(figsize=(10, 8))
    tea.imshow(
        fig,
        ax,
        arc_data,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        title=title,
    )
    if xlim is None:
        xlim = [-0.5, FRIDA_NAXIS1_HAWAII.value - 0.5]
    else:
        xlim[0] -= 1  # (0-based)
        xlim[1] -= 1  # (0-based)
    if ylim is None:
        ylim = [-0.5, FRIDA_NAXIS2_HAWAII.value - 0.5]
    else:
        ylim[0] -= 1  # (0-based)
        ylim[1] -= 1  # (0-based)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    # The axis limits must be set before plotting the boundary polynomials
    # (they are evaluated within the current x-axis limits)
    plot_fitted_boundary_polynomials(ax, list_poly_left, list_poly_right, show_sliceid)
    plot_traces(ax, list_poly_traces_all_slices, show_traceid=False)
    plot_arc_lines(ax, list_arc_line_tables)
    for list_arc_line_fits in list_arc_line_fits_all_slices:
        if list_arc_line_fits is not None:
            plot_arc_line_polynomials(ax, list_arc_line_fits)
    plot_reference_points(ax, list_reference_points_all_slices)
    plot_fmap_prediction(ax, list_fmap_all_slices)

    interactive_image_display(fig, ax, arc_data, vmin, vmax)

    # Display the rectified image (after closing the previous window)
    if nrectified > 0:
        title = f"Rectified image: {Path(arc_image).name}"
        title += f"\n2D polynomial order: {order_fmap}, resampling: {resampling}"
        if vlim is not None:
            vmin_rect, vmax_rect = vlim
        else:
            vmin_rect, vmax_rect = ZScaleInterval().get_limits(rectified_image[np.isfinite(rectified_image)])
        fig, ax = plt.subplots(figsize=(10, 8))
        tea.imshow(
            fig,
            ax,
            rectified_image,
            vmin=vmin_rect,
            vmax=vmax_rect,
            aspect="auto",
            title=title,
        )
        ax.set_xlim(xlim)  # same horizontal axis (0-based) as the detector image
        ax.set_ylim(-0.5, rectified_image.shape[0] - 0.5)
        # Slice limits (pixel edges, 0-based) and slice labels
        for islice in range(FRIDA_NSLICES + 1):
            ax.axhline(islice * nifu - 0.5, color="white", linestyle="--", linewidth=0.5)
        if show_sliceid:
            # Same labels as in plot_fitted_boundary_polynomials, at the centre of each slice
            for islice in range(FRIDA_NSLICES):
                ax.text(
                    (xlim[0] + xlim[1]) / 2,
                    (islice + 0.5) * nifu - 0.5,
                    f"id#{sliceid_from_sliceindex(islice)}",
                    color="white",
                    fontsize=10,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    alpha=1.0,
                    bbox=dict(facecolor="black", alpha=0.3, edgecolor="black", boxstyle="round,pad=0.5"),
                )
        interactive_image_display(fig, ax, rectified_image, vmin_rect, vmax_rect)

        # Display the median spectra of the slices (after closing the previous window):
        # one row per slice, in the order of the slice number
        title = f"Median spectra of the slices: {Path(arc_image).name}"
        title += (
            f"\n(central {100 * FRACTION_ROWS_SLICE_SPECTRA:.0f}% of the rows of each slice in the rectified image)"
        )
        vmin_spec, vmax_spec = ZScaleInterval().get_limits(slice_spectra[np.isfinite(slice_spectra)])
        fig, ax = plt.subplots(figsize=(10, 8))
        tea.imshow(
            fig,
            ax,
            slice_spectra,
            vmin=vmin_spec,
            vmax=vmax_spec,
            aspect="auto",
            title=title,
        )
        ax.set_xlim(xlim)  # same horizontal axis (0-based) as the detector image
        ax.set_ylim(-0.5, FRIDA_NSLICES - 0.5)
        ax.set_ylabel("Slice index (0-based)")
        if show_sliceid:
            # Same labels as in plot_fitted_boundary_polynomials, at the centre of each row
            for islice in range(FRIDA_NSLICES):
                ax.text(
                    (xlim[0] + xlim[1]) / 2,
                    islice,
                    f"id#{sliceid_from_sliceindex(islice)}",
                    color="white",
                    fontsize=10,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    alpha=1.0,
                    bbox=dict(facecolor="black", alpha=0.3, edgecolor="black", boxstyle="round,pad=0.5"),
                )
        interactive_image_display(fig, ax, slice_spectra, vmin_spec, vmax_spec)

    return rectified_image, slice_spectra


def expand_slice_spectra(slice_spectra):
    """Build an image with the layout of the rectified image from the slice spectra

    Each slice spectrum is repeated in the FRIDA_NAXIS2_IFU rows of its
    slice, so that the result can be compared pixel by pixel with the
    rectified image.

    Parameters
    ----------
    slice_spectra : numpy.ndarray
        Spectra of the slices, as returned by extract_slice_spectra, with
        shape (FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII).

    Returns
    -------
    image_spectra : numpy.ndarray
        Image with shape (FRIDA_NAXIS2_IFU * FRIDA_NSLICES,
        FRIDA_NAXIS1_HAWAII), where the rows islice * FRIDA_NAXIS2_IFU to
        (islice + 1) * FRIDA_NAXIS2_IFU - 1 (0-based) contain the spectrum
        of the slice index islice.

    Raises
    ------
    ValueError
        If the shape of slice_spectra is not the expected one.
    """
    slice_spectra = np.asarray(slice_spectra, dtype=float)
    expected_shape = (FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII.value)
    if slice_spectra.shape != expected_shape:
        raise ValueError(
            f"Unexpected shape of slice_spectra: {slice_spectra.shape}. Expected value is {expected_shape}."
        )
    return np.repeat(slice_spectra, FRIDA_NAXIS2_IFU.value, axis=0)


def compute_cube_from_rectified_image(rectified_image, logger=None):
    """Compute a 3D data cube from the rectified image

    The slices of the rectified image, stacked in the order of the slice
    number (detector order), are reordered by slice ID (order of the
    slices in the IFU), which is the order expected by
    numina.instrument.simulation.ifu.compute_image3d_ifu_from_rss_method1
    (the same order of the slices in the IFU-to-detector model). This
    function is then used to build the data cube, without convolution in
    the spectral direction.

    Parameters
    ----------
    rectified_image : numpy.ndarray
        Rectified image, as returned by rectify_slices, with shape
        (FRIDA_NAXIS2_IFU * FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII).
    logger : logging.Logger or None, optional
        Logger passed to compute_image3d_ifu_from_rss_method1. If None,
        the default logger of that function is used.

    Returns
    -------
    image3d : numpy.ndarray
        Data cube with shape (FRIDA_NAXIS1_HAWAII, FRIDA_NAXIS2_IFU,
        FRIDA_NAXIS1_IFU), i.e., (spectral pixel, position along the
        slice, position perpendicular to the slices) in numpy order.
        The slice with ID n occupies the columns
        (n - 1) * FRIDA_OVERSAMPLING_SLICE_WIDTH to
        n * FRIDA_OVERSAMPLING_SLICE_WIDTH - 1 (0-based) of the last
        axis, and its flux is divided equally among them, so that the
        total flux is preserved. The slices not rectified are NaN.

    Raises
    ------
    ValueError
        If the shape of rectified_image is not the expected one.
    """
    nifu = FRIDA_NAXIS2_IFU.value
    naxis1 = FRIDA_NAXIS1_HAWAII.value
    rectified_image = np.asarray(rectified_image, dtype=float)
    if rectified_image.shape != (nifu * FRIDA_NSLICES, naxis1):
        raise ValueError(
            f"Unexpected shape of rectified_image: {rectified_image.shape}. "
            f"Expected value is {(nifu * FRIDA_NSLICES, naxis1)}."
        )

    # Reorder the slices from slice number (detector) order to slice ID (IFU) order:
    # the block k (0-based) of the reordered image is the slice with ID k + 1
    slice_index = sliceindex_from_sliceid(np.arange(1, FRIDA_NSLICES + 1))
    rss_sliceid_order = rectified_image.reshape(FRIDA_NSLICES, nifu, naxis1)[slice_index].reshape(-1, naxis1)

    return compute_image3d_ifu_from_rss_method1(
        image2d_rss_method1=rss_sliceid_order,
        naxis1_detector=FRIDA_NAXIS1_HAWAII,
        naxis1_ifu=FRIDA_NAXIS1_IFU,
        naxis2_ifu=FRIDA_NAXIS2_IFU,
        nslices=FRIDA_NSLICES,
        noversampling_slice_width=FRIDA_OVERSAMPLING_SLICE_WIDTH,
        spkernel=None,  # no convolution in the spectral direction
        logger=logger,
    )


def add_sliceid_keywords(header):
    """Add the slice ID of each slice number to a FITS header

    The keywords SLCIDnn (nn = slice number, 1-based, two digits) store
    the slice ID (order of the slices in the IFU) of the block of
    FRIDA_NAXIS2_IFU rows that occupies the slice number nn in images
    with the layout of the rectified image (slices stacked along NAXIS2
    in the order of the slice number). Two COMMENT cards explaining
    these keywords are also added.

    Parameters
    ----------
    header : astropy.io.fits.Header
        Header to be updated in place.
    """
    for islice in range(FRIDA_NSLICES):
        header[f"SLCID{islice + 1:02d}"] = (
            int(sliceid_from_sliceindex(islice)),
            f"Slice ID of slice number {islice + 1}",
        )
    header["COMMENT"] = "SLCIDnn: slice ID of slice number nn. To recompose the IFU, place"
    header["COMMENT"] = "the slices in increasing order of slice ID (see the CUBE3D extension)."


def main(args=None):

    parser = argparse.ArgumentParser(
        description="Compute mapping from slice traces and arc image",
        formatter_class=RichHelpFormatter,
    )
    parser.add_argument("--arc-image", help="Arc image file", type=str, required=True)
    parser.add_argument(
        "--arc-lines", help="File with arc lines found by fridadrp-find_arc_lines", type=str, required=True
    )
    parser.add_argument(
        "--traces", help="Path to the file with the slice trace polynomials (optional)", type=str, required=True
    )
    parser.add_argument(
        "--voffset",
        help="Vertical offset to apply to the slice boundaries (default: 0.0 pixels; + upward, - downward). "
        "If more than one value is provided, a polynomial of degree len(voffset)-1 will be fitted "
        "to the offsets and applied to the slice boundaries.",
        type=float,
        nargs="+",
        default=[0.0],
    )
    parser.add_argument(
        "--deg",
        help="Degree of the polynomial fitted to each arc line (default: 2)",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--order-fmap",
        help="Order of the 2D polynomial transformation of each slice (default: 3)",
        type=int,
        default=3,
        choices=list(range(1, NMAX_ORDER + 1)),
    )
    parser.add_argument(
        "--trace-positions",
        help="Position of each trace within the slice in units of the trace spacing (default: 0 1 2 3 4 6)",
        type=float,
        nargs="+",
        default=[0, 1, 2, 3, 4, 6],
    )
    parser.add_argument(
        "--resampling",
        help="Resampling method to rectify the slices: 1 = nearest neighbour, 2 = flux preserving (default: 2)",
        type=int,
        default=2,
        choices=[1, 2],
    )
    parser.add_argument(
        "--save-intermediate-results",
        help="If set, save intermediate results (default is False)",
        action="store_true",
    )
    parser.add_argument(
        "--slicenum-list",
        help=f"Slice number (from 1 to {FRIDA_NSLICES}; 0=ALL, default)",
        type=int,
        nargs="+",
        default=[0],
        choices=list(range(0, FRIDA_NSLICES + 1)),
    )
    parser.add_argument(
        "--sliceid-list",
        help=f"Slice ID (from 1 to {FRIDA_NSLICES}; 0=ALL, default)",
        type=int,
        nargs="+",
        default=[0],
        choices=list(range(0, FRIDA_NSLICES + 1)),
    )
    parser.add_argument("--show-sliceid", help="Overplot slice ID", action="store_true")
    parser.add_argument(
        "--xlim",
        help="X-axis limits for the plot (xmin, xmax); array indices (1-based along NAXIS1 axis)",
        type=float,
        nargs=2,
        default=None,
    )
    parser.add_argument(
        "--ylim",
        help="Y-axis limits for the plot (ymin, ymax); array indices (1-based along NAXIS2 axis)",
        type=float,
        nargs=2,
        default=None,
    )
    parser.add_argument(
        "--vlim",
        help="Background and foreground limits (vmin, vmax)",
        type=float,
        nargs=2,
        default=None,
    )

    # Include default arguments for common actions, and initialize console and logging
    myscript = NuminaScriptDefinition(parser, argv=args)
    args = myscript.args
    logger = myscript.logger

    # Check the input files are defined
    if args.arc_image is None:
        raise ValueError("No input arc image file defined. Please provide a valid --arc-image file.")
    if args.arc_lines is None:
        raise ValueError("No input arc lines file defined. Please provide a valid --arc-lines file.")
    if args.traces is None:
        raise ValueError("No input slice trace polynomials file defined. Please provide a valid --traces file.")

    # Compute the mapping from slice traces and an arc image
    logger.info("Computing mapping from slice traces and arc image...")
    rectified_image, slice_spectra = compute_fmap_from_traces_arc(
        arc_image=args.arc_image,
        arc_lines=args.arc_lines,
        traces_file=args.traces,
        voffset=args.voffset,
        show_sliceid=args.show_sliceid,
        xlim=args.xlim,
        ylim=args.ylim,
        vlim=args.vlim,
        deg=args.deg,
        order_fmap=args.order_fmap,
        trace_positions=args.trace_positions,
        resampling=args.resampling,
        slicenum_list=args.slicenum_list,
        sliceid_list=args.sliceid_list,
    )

    # Save the rectified arc image to a FITS file if intermediate results are requested
    if args.save_intermediate_results:
        hdu = fits.PrimaryHDU(rectified_image.astype(np.float32))
        hdr = hdu.header
        hdr["INSTRUME"] = ("FRIDA", "Instrument name")
        hdr["KEYCODE"] = ("RECTIFIED_SLICES", "Rectified slices (fmap_from_traces_arc)")
        hdr["IMAGE"] = (Path(args.arc_image).name, "Input arc image")
        hdr["ARCLINES"] = (Path(args.arc_lines).name, "Arc lines file")
        hdr["TRACES"] = (Path(args.traces).name, "Traces file")
        hdr["VOFFSET"] = (" ".join(str(value) for value in args.voffset), "[pix] Vertical offset")
        hdr["DEG"] = (args.deg, "Degree of the arc line polynomials")
        hdr["ORDFMAP"] = (args.order_fmap, "Order of the 2D polynomial transformation")
        hdr["RESAMPL"] = (args.resampling, "1: nearest neighbour, 2: flux preserving")
        hdr["NIFU"] = (FRIDA_NAXIS2_IFU.value, "Number of rows per slice")
        hdr["NSLWIDTH"] = (FRIDA_OVERSAMPLING_SLICE_WIDTH, "Number of pixels across each slice")
        hdr["UUID"] = (str(uuid.uuid4()), "Unique identifier of this run")
        hdr["COMMENT"] = "Slices stacked along NAXIS2 in the order of the slice number:"
        hdr["COMMENT"] = "slice number n occupies the rows (n-1)*NIFU+1 to n*NIFU (1-based)."
        hdr["COMMENT"] = "The rows of the slices not rectified are NaN."
        add_sliceid_keywords(hdr)
        # Extension with the median spectrum of each slice repeated in all its rows
        hdu_spectra = fits.ImageHDU(expand_slice_spectra(slice_spectra).astype(np.float32), name="MEDSPEC")
        hdr_spectra = hdu_spectra.header
        hdr_spectra["INSTRUME"] = ("FRIDA", "Instrument name")
        hdr_spectra["FRACROWS"] = (FRACTION_ROWS_SLICE_SPECTRA, "Fraction of central rows employed")
        hdr_spectra["NIFU"] = (FRIDA_NAXIS2_IFU.value, "Number of rows per slice")
        hdr_spectra["NSLWIDTH"] = (FRIDA_OVERSAMPLING_SLICE_WIDTH, "Number of pixels across each slice")
        hdr_spectra["COMMENT"] = "Median spectrum of the central rows of each slice of the"
        hdr_spectra["COMMENT"] = "rectified image (primary HDU), repeated in all the rows of the slice."
        add_sliceid_keywords(hdr_spectra)
        # Extension with the rectified image rearranged as a 3D data cube
        image3d = compute_cube_from_rectified_image(rectified_image, logger=logger)
        hdu_cube = fits.ImageHDU(image3d.astype(np.float32), name="CUBE3D")
        hdr_cube = hdu_cube.header
        hdr_cube["INSTRUME"] = ("FRIDA", "Instrument name")
        hdr_cube["NIFU"] = (FRIDA_NAXIS2_IFU.value, "Number of pixels along each slice")
        hdr_cube["NSLWIDTH"] = (FRIDA_OVERSAMPLING_SLICE_WIDTH, "Number of pixels across each slice")
        hdr_cube["COMMENT"] = "Rectified image (primary HDU) rearranged as a 3D data cube:"
        hdr_cube["COMMENT"] = "NAXIS1: perpendicular to the slices; slice ID n occupies the"
        hdr_cube["COMMENT"] = "pixels (n-1)*NSLWIDTH+1 to n*NSLWIDTH (1-based), and its flux"
        hdr_cube["COMMENT"] = "is divided equally among them."
        hdr_cube["COMMENT"] = "NAXIS2: along the slices (NIFU pixels)."
        hdr_cube["COMMENT"] = "NAXIS3: spectral direction, in rectified pixels (no wavelength"
        hdr_cube["COMMENT"] = "calibration): the same wavelength can fall in slightly different"
        hdr_cube["COMMENT"] = "pixels in different slices."
        hdr_cube["COMMENT"] = "The slices not rectified are NaN."
        # Output file name: name of the arc image with the suffix "_rectified1" before ".fits"
        # (appended to the full name if it does not end with ".fits")
        arc_image_name = Path(args.arc_image).name
        if arc_image_name.endswith(".fits"):
            arc_image_name = arc_image_name[: -len(".fits")]
        output_rectified = Path(args.output_dir) / f"{arc_image_name}_rectified1.fits"
        fits.HDUList([hdu, hdu_spectra, hdu_cube]).writeto(output_rectified, overwrite=True)
        logger.info(
            f"Rectified arc image, median slice spectra and 3D data cube saved to FITS file: {output_rectified}"
        )

    # Display goodbye message and save console if recording is enabled
    myscript.goodbye_message_and_save_console()


if __name__ == "__main__":
    main()
