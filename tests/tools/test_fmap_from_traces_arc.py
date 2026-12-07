#
# Copyright 2026 Universidad Complutense de Madrid
#
# This file is part of FRIDA DRP
#
# SPDX-License-Identifier: GPL-3.0-or-later
# License-Filename: LICENSE.txt
#

"""Tests for fmap_from_traces_arc"""

from astropy.io import fits
from astropy.table import Table
from matplotlib.figure import Figure
import numpy as np
from numpy.polynomial import Polynomial
import pytest

from fridadrp.core import FRIDA_NAXIS1_HAWAII
from fridadrp.core import FRIDA_NAXIS1_IFU
from fridadrp.core import FRIDA_NAXIS2_IFU
from fridadrp.core import FRIDA_NSLICES
from fridadrp.core import FRIDA_OVERSAMPLING_SLICE_WIDTH
from fridadrp.core import sliceid_from_sliceindex
from fridadrp.tools.fmap_from_traces_arc import add_sliceid_keywords
from fridadrp.tools.fmap_from_traces_arc import compute_cube_from_rectified_image
from fridadrp.tools.fmap_from_traces_arc import compute_fmap_from_traces_arc
from fridadrp.tools.fmap_from_traces_arc import compute_reference_points
from fridadrp.tools.fmap_from_traces_arc import expand_slice_spectra
from fridadrp.tools.fmap_from_traces_arc import extract_slice_spectra
from fridadrp.tools.fmap_from_traces_arc import fit_arc_line_polynomials
from fridadrp.tools.fmap_from_traces_arc import fit_slice_fmap
from fridadrp.tools.fmap_from_traces_arc import fit_trace_positions
from fridadrp.tools.fmap_from_traces_arc import plot_arc_line_polynomials
from fridadrp.tools.fmap_from_traces_arc import plot_arc_lines
from fridadrp.tools.fmap_from_traces_arc import plot_fmap_prediction
from fridadrp.tools.fmap_from_traces_arc import plot_reference_points
from fridadrp.tools.fmap_from_traces_arc import rectified_x_of_arc_lines
from fridadrp.tools.fmap_from_traces_arc import rectified_y_of_curves
from fridadrp.tools.fmap_from_traces_arc import rectify_slices


def test_plot_arc_lines():
    list_tables = [None] * FRIDA_NSLICES
    list_tables[0] = Table({"row_index": [10, 11], "x_peak": [100.5, 101.5]})
    list_tables[1] = Table({"row_index": np.array([], dtype=int), "x_peak": np.array([], dtype=float)})
    list_tables[5] = Table({"row_index": [80], "x_peak": [300.25]})
    ax = Figure().subplots()
    line = plot_arc_lines(ax, list_tables, color="red")
    # A single line with the points of all the slices (0-based array indices)
    assert list(ax.lines) == [line]
    assert np.allclose(line.get_xdata(), [100.5, 101.5, 300.25])
    assert np.allclose(line.get_ydata(), [10, 11, 80])
    assert line.get_linestyle() == "None"
    assert line.get_color() == "red"


def test_plot_arc_lines_without_detections():
    list_tables = [None] * FRIDA_NSLICES
    list_tables[3] = Table({"row_index": np.array([], dtype=int), "x_peak": np.array([], dtype=float)})
    ax = Figure().subplots()
    assert plot_arc_lines(ax, list_tables) is None
    assert len(ax.lines) == 0


# Synthetic arc lines (x_peak as a function of row_index, 0-based array indices)
POLY_LINE1 = Polynomial([300.0, 0.05, 1.0e-4])
POLY_LINE2 = Polynomial([700.0, -0.02, 2.0e-4])


def _synthetic_arc_line_table():
    """Table with the structure of read_arc_lines: two lines, a short one and a NaN value."""
    rows1 = np.arange(100, 160)
    rows2 = np.arange(102, 158)
    x2 = POLY_LINE2(rows2.astype(float))
    x2[10] = np.nan  # failed fit in one row (it must be ignored)
    feature_id = np.concatenate([np.full(rows1.size, 1), np.full(rows2.size, 2), [3, 3]])
    row_index = np.concatenate([rows1, rows2, [120, 121]])
    x_peak = np.concatenate([POLY_LINE1(rows1.astype(float)), x2, [900.0, 900.5]])
    return Table({"feature_id": feature_id, "row_index": row_index, "x_peak": x_peak})


def test_fit_arc_line_polynomials():
    list_fits = fit_arc_line_polynomials(_synthetic_arc_line_table(), deg=2)
    # Line 3 has only 2 points (< deg + 1) and is skipped
    assert [fit["feature_id"] for fit in list_fits] == [1, 2]
    fit1, fit2 = list_fits
    assert np.allclose(fit1["poly"].coef, POLY_LINE1.coef)
    assert np.allclose(fit2["poly"].coef, POLY_LINE2.coef)
    assert (fit1["row_min"], fit1["row_max"], fit1["npoints"]) == (100.0, 159.0, 60)
    # The row with NaN x_peak is not fitted
    assert (fit2["row_min"], fit2["row_max"], fit2["npoints"]) == (102.0, 157.0, 55)
    assert fit1["rms"] < 1e-8 and fit2["rms"] < 1e-8


def test_fit_arc_line_polynomials_degree_zero():
    # With deg=0 the two-point line is also fitted (constant = mean of x_peak)
    list_fits = fit_arc_line_polynomials(_synthetic_arc_line_table(), deg=0)
    assert [fit["feature_id"] for fit in list_fits] == [1, 2, 3]
    assert np.allclose(list_fits[2]["poly"].coef, [900.25])


def test_plot_arc_line_polynomials():
    list_fits = fit_arc_line_polynomials(_synthetic_arc_line_table(), deg=2)
    ax = Figure().subplots()
    list_lines = plot_arc_line_polynomials(ax, list_fits, color="yellow")
    assert list(ax.lines) == list_lines
    assert len(list_lines) == 2
    for line, fit in zip(list_lines, list_fits):
        ydata = line.get_ydata()
        # The polynomial gives the NAXIS1 position (x) as a function of the NAXIS2 position (y)
        assert np.allclose(line.get_xdata(), fit["poly"](ydata))
        assert (ydata[0], ydata[-1]) == (fit["row_min"], fit["row_max"])
        assert line.get_color() == "yellow"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"deg": -1}, "deg"),
        ({"slicenum_list": [1], "sliceid_list": [1]}, "Cannot specify both"),
        ({"order_fmap": 0}, "order_fmap"),
        ({"order_fmap": 8}, "order_fmap"),
        ({"trace_positions": [0]}, "trace_positions"),
        ({"trace_positions": [0, 2, 1]}, "trace_positions"),
        ({"resampling": 3}, "resampling"),
    ],
)
def test_compute_fmap_from_traces_arc_invalid_parameters(kwargs, match):
    # The parameters are checked before reading the input files
    with pytest.raises(ValueError, match=match):
        compute_fmap_from_traces_arc("missing_arc.fits", "missing_lines.fits", "missing_traces.fits", **kwargs)


def _arc_line_fit(feature_id, poly, row_min, row_max):
    """Fitted arc line with the structure returned by fit_arc_line_polynomials."""
    return dict(feature_id=feature_id, poly=poly, row_min=row_min, row_max=row_max, npoints=10, rms=0.0)


def test_compute_reference_points_constant_curves():
    # Horizontal boundaries and traces (y = constant): the intersections are y = c, x = P(c)
    list_fits = [_arc_line_fit(1, POLY_LINE1, 100.0, 160.0), _arc_line_fit(2, POLY_LINE2, 100.0, 160.0)]
    constants = [98.0, 120.0, 140.0, 162.0]  # left boundary, two traces, right boundary
    table = compute_reference_points(
        list_fits,
        Polynomial([constants[0]]),
        Polynomial([constants[-1]]),
        [Polynomial([c]) for c in constants[1:-1]],
    )
    assert len(table) == 8
    assert list(table["feature_id"]) == [1] * 4 + [2] * 4
    assert list(table["curve_index"]) == [0, 1, 2, 3] * 2
    assert list(table["curve_type"]) == ["left", "trace", "trace", "right"] * 2
    assert np.all(table["converged"])
    assert np.all(table["niter"] <= 2)
    assert np.array_equal(table["y"], constants * 2)
    assert np.allclose(table["x"], np.concatenate([POLY_LINE1(constants), POLY_LINE2(constants)]))
    # Only the boundaries are outside the row range of the arc lines
    assert np.allclose(table["extrapolation"], [2.0, 0.0, 0.0, 2.0] * 2)


def test_compute_reference_points_tilted_curves():
    # Slopes of the boundaries and traces ~1e-2, curved arc lines
    poly_left = Polynomial([95.0, 0.010, 1.0e-6])
    poly_right = Polynomial([163.0, 0.012, -1.0e-6])
    list_poly_traces = [Polynomial([118.0, 0.011]), Polynomial([141.0, 0.0115, 5.0e-7])]
    list_fits = [_arc_line_fit(1, POLY_LINE1, 100.0, 160.0), _arc_line_fit(2, POLY_LINE2, 100.0, 160.0)]
    table = compute_reference_points(list_fits, poly_left, poly_right, list_poly_traces)
    assert np.all(table["converged"])
    curves = [poly_left] + list_poly_traces + [poly_right]
    for row in table:
        poly_arc = POLY_LINE1 if row["feature_id"] == 1 else POLY_LINE2
        poly_curve = curves[row["curve_index"]]
        # The point lies on both curves
        assert np.isclose(row["x"], poly_arc(row["y"]), rtol=0, atol=1e-9)
        assert np.isclose(row["y"], poly_curve(row["x"]), rtol=0, atol=1e-9)
        expected_extrapolation = max(100.0 - row["y"], row["y"] - 160.0, 0.0)
        assert np.isclose(row["extrapolation"], expected_extrapolation)
    # Nearly perpendicular curves: fast convergence
    assert np.max(table["niter"]) <= 6


def test_compute_reference_points_not_converged():
    # x = y + 1 and y = x have no intersection: the iteration does not converge
    list_fits = [_arc_line_fit(1, Polynomial([1.0, 1.0]), 0.0, 10.0)]
    table = compute_reference_points(list_fits, None, None, [Polynomial([0.0, 1.0])], maxiter=20)
    assert len(table) == 1
    assert not table["converged"][0]
    assert table["niter"][0] == 20
    assert np.isnan(table["x"][0]) and np.isnan(table["y"][0]) and np.isnan(table["extrapolation"][0])


def test_compute_reference_points_missing_boundary():
    list_fits = [_arc_line_fit(1, POLY_LINE1, 100.0, 160.0)]
    table = compute_reference_points(list_fits, None, Polynomial([162.0]), [Polynomial([130.0])])
    # The missing left boundary is skipped; the curve indices are not renumbered
    assert list(table["curve_index"]) == [1, 2]
    assert list(table["curve_type"]) == ["trace", "right"]


def test_compute_reference_points_without_arc_lines():
    table = compute_reference_points([], Polynomial([98.0]), Polynomial([162.0]), [Polynomial([130.0])])
    assert len(table) == 0
    assert table.colnames == [
        "feature_id",
        "curve_index",
        "curve_type",
        "x",
        "y",
        "niter",
        "converged",
        "extrapolation",
    ]


def test_plot_reference_points():
    list_fits = [_arc_line_fit(1, POLY_LINE1, 100.0, 160.0)]
    table_ok = compute_reference_points(list_fits, Polynomial([98.0]), Polynomial([162.0]), [])
    table_bad = compute_reference_points(
        [_arc_line_fit(1, Polynomial([1.0, 1.0]), 0.0, 10.0)], None, None, [Polynomial([0.0, 1.0])], maxiter=5
    )
    list_tables = [None] * FRIDA_NSLICES
    list_tables[0] = table_ok
    list_tables[1] = table_bad
    ax = Figure().subplots()
    line = plot_reference_points(ax, list_tables)
    # Only the converged points are plotted
    assert list(ax.lines) == [line]
    assert np.allclose(line.get_xdata(), table_ok["x"])
    assert np.allclose(line.get_ydata(), table_ok["y"])
    # Nothing to plot
    assert plot_reference_points(Figure().subplots(), [None, table_bad]) is None


TRACE_POSITIONS = [0, 1, 2, 3, 4, 6]


def _synthetic_slices(alpha, delta, trace_positions=TRACE_POSITIONS):
    """Tilted boundaries and traces of all the slices with known relative trace positions."""
    list_poly_left, list_poly_right, list_poly_traces_all_slices = [], [], []
    for islice in range(FRIDA_NSLICES):
        poly_left = Polynomial([10.0 + 68.0 * islice, 0.01, 1.0e-6])
        # slice width varying along NAXIS1 and from slice to slice
        poly_width = Polynomial([60.0 + 0.1 * islice, -0.002])
        list_poly_left.append(poly_left)
        list_poly_right.append(poly_left + poly_width)
        list_poly_traces_all_slices.append([poly_left + (alpha + delta * n) * poly_width for n in trace_positions])
    return list_poly_left, list_poly_right, list_poly_traces_all_slices


def test_fit_trace_positions():
    alpha, delta = 0.12, 0.125
    list_poly_left, list_poly_right, list_poly_traces = _synthetic_slices(alpha, delta)
    # Slice without boundaries: skipped
    list_poly_left[3] = None
    trace_fit = fit_trace_positions(list_poly_left, list_poly_right, list_poly_traces, TRACE_POSITIONS)
    assert trace_fit["nslices"] == FRIDA_NSLICES - 1
    assert np.isclose(trace_fit["alpha"], alpha)
    assert np.isclose(trace_fit["delta"], delta)
    assert np.isclose(trace_fit["beta"], 1 - alpha - 6 * delta)
    assert trace_fit["rms"] < 1e-12
    assert np.allclose(trace_fit["mean_residual_traces"], 0.0, atol=1e-12)
    assert np.isnan(trace_fit["alpha_slices"][3]) and np.isnan(trace_fit["delta_slices"][3])
    valid = np.arange(FRIDA_NSLICES) != 3
    assert np.allclose(trace_fit["alpha_slices"][valid], alpha)
    assert np.allclose(trace_fit["delta_slices"][valid], delta)


def test_fit_trace_positions_wrong_number_of_traces():
    list_poly_left, list_poly_right, list_poly_traces = _synthetic_slices(0.12, 0.125)
    with pytest.raises(ValueError, match="trace positions"):
        fit_trace_positions(list_poly_left, list_poly_right, list_poly_traces, [0, 1, 2, 3, 4])


def test_rectified_y_of_curves():
    alpha, delta = 0.12, 0.125
    y_rect = rectified_y_of_curves(alpha, delta, TRACE_POSITIONS)
    nifu = FRIDA_NAXIS2_IFU.value
    # Boundaries at the outer edges of the rectified slice (0-based array indices)
    assert y_rect[0] == -0.5 and y_rect[-1] == nifu - 0.5
    assert np.allclose(y_rect[1:-1], -0.5 + nifu * (alpha + delta * np.array(TRACE_POSITIONS)))


def test_rectified_x_of_arc_lines():
    list_fits = [_arc_line_fit(1, POLY_LINE1, 100.0, 160.0), _arc_line_fit(2, POLY_LINE2, 100.0, 160.0)]
    x_rect = rectified_x_of_arc_lines(list_fits, Polynomial([98.0]), Polynomial([162.0]))
    # Horizontal boundaries: the midline is y = 130
    assert x_rect.keys() == {1, 2}
    assert np.isclose(x_rect[1], POLY_LINE1(130.0))
    assert np.isclose(x_rect[2], POLY_LINE2(130.0))


# Known 2D transformation of order 2 (coefficients as in numina.array.distortion.fmap)
AIJ = np.array([50.0, 1.02, 0.3, 1.0e-5, 2.0e-4, -1.0e-3])
BIJ = np.array([200.0, 0.01, 0.95, 2.0e-6, 1.0e-5, 5.0e-4])


def _synthetic_reference_points(nlines=5, y_rect_curves=None):
    """Reference points generated with the known transformation."""
    if y_rect_curves is None:
        y_rect_curves = rectified_y_of_curves(0.12, 0.125, TRACE_POSITIONS)
    x_rect_arc_lines = {fid: 150.0 + 350.0 * (fid - 1) for fid in range(1, nlines + 1)}
    feature_id = np.repeat(list(x_rect_arc_lines.keys()), len(y_rect_curves))
    curve_index = np.tile(np.arange(len(y_rect_curves)), nlines)
    x_rect = np.array([x_rect_arc_lines[fid] for fid in feature_id])
    y_rect = y_rect_curves[curve_index]
    x_orig = AIJ[0] + AIJ[1] * x_rect + AIJ[2] * y_rect + AIJ[3] * x_rect**2 + AIJ[4] * x_rect * y_rect
    x_orig += AIJ[5] * y_rect**2
    y_orig = BIJ[0] + BIJ[1] * x_rect + BIJ[2] * y_rect + BIJ[3] * x_rect**2 + BIJ[4] * x_rect * y_rect
    y_orig += BIJ[5] * y_rect**2
    table = Table(
        {
            "feature_id": feature_id,
            "curve_index": curve_index,
            "x": x_orig,
            "y": y_orig,
            "converged": np.ones(feature_id.size, dtype=bool),
        }
    )
    return table, x_rect_arc_lines, y_rect_curves


def test_fit_slice_fmap():
    table, x_rect_arc_lines, y_rect_curves = _synthetic_reference_points()
    # Not converged point and arc line without x_rect: both ignored
    table["converged"][0] = False
    x_rect_arc_lines[5] = np.nan
    fmap_fit = fit_slice_fmap(table, x_rect_arc_lines, y_rect_curves, order_fmap=2)
    assert fmap_fit["order"] == 2
    assert fmap_fit["npoints"] == len(table) - 1 - len(y_rect_curves)
    assert np.allclose(fmap_fit["aij"], AIJ, rtol=1e-6, atol=1e-9)
    assert np.allclose(fmap_fit["bij"], BIJ, rtol=1e-6, atol=1e-9)
    assert fmap_fit["rms_x"] < 1e-6 and fmap_fit["rms_y"] < 1e-6
    assert np.allclose(fmap_fit["x_rect"], [150.0, 500.0, 850.0, 1200.0])
    assert np.allclose(fmap_fit["y_rect"], y_rect_curves)


def test_fit_slice_fmap_not_enough_arc_lines():
    # Order 3 needs at least 4 arc lines
    table, x_rect_arc_lines, y_rect_curves = _synthetic_reference_points(nlines=3)
    assert fit_slice_fmap(table, x_rect_arc_lines, y_rect_curves, order_fmap=3) is None


def test_plot_fmap_prediction():
    table, x_rect_arc_lines, y_rect_curves = _synthetic_reference_points()
    fmap_fit = fit_slice_fmap(table, x_rect_arc_lines, y_rect_curves, order_fmap=2)
    ax = Figure().subplots()
    list_lines = plot_fmap_prediction(ax, [None, fmap_fit])
    # Predicted points + one dashed line per arc line and per curve
    assert list(ax.lines) == list_lines
    assert len(list_lines) == 1 + len(x_rect_arc_lines) + len(y_rect_curves)
    assert np.allclose(list_lines[0].get_xdata(), table["x"])
    assert np.allclose(list_lines[0].get_ydata(), table["y"])
    assert all(line.get_linestyle() == "--" for line in list_lines[1:])
    # Nothing to plot
    assert plot_fmap_prediction(Figure().subplots(), [None, None]) == []


def _linear_fmap_fit(yoffset, yscale):
    """Order-1 transformation x_orig = x_rect, y_orig = yoffset + yscale * y_rect."""
    return dict(order=1, aij=np.array([0.0, 1.0, 0.0]), bij=np.array([yoffset, 0.0, yscale]))


@pytest.mark.parametrize("resampling", [1, 2])
def test_rectify_slices_integer_shift(resampling):
    nifu = FRIDA_NAXIS2_IFU.value
    naxis1 = FRIDA_NAXIS1_HAWAII.value
    rng = np.random.default_rng(1234)
    image2d = rng.uniform(0.0, 100.0, size=(2048, naxis1))
    list_fmap_fits = [None] * FRIDA_NSLICES
    list_fmap_fits[2] = _linear_fmap_fit(yoffset=100.0, yscale=1.0)
    rectified_image = rectify_slices(image2d, list_fmap_fits, resampling=resampling)
    assert rectified_image.shape == (nifu * FRIDA_NSLICES, naxis1)
    # The rows of slice index 2 are the detector rows 100 to 100 + nifu - 1
    rows = slice(2 * nifu, 3 * nifu)
    assert np.allclose(rectified_image[rows, :], image2d[100 : 100 + nifu, :])
    # The other slices are NaN
    mask = np.ones(rectified_image.shape[0], dtype=bool)
    mask[rows] = False
    assert np.all(np.isnan(rectified_image[mask, :]))


def test_rectify_slices_flux_conservation():
    # Constant image and a slice compressed by a factor 0.8 along NAXIS2: with the flux
    # preserving resampling each rectified pixel collects the signal of 0.8 detector pixels
    nifu = FRIDA_NAXIS2_IFU.value
    image2d = np.full((2048, FRIDA_NAXIS1_HAWAII.value), 10.0)
    list_fmap_fits = [None] * FRIDA_NSLICES
    list_fmap_fits[0] = _linear_fmap_fit(yoffset=500.0, yscale=0.8)
    rectified_image = rectify_slices(image2d, list_fmap_fits, resampling=2)
    assert np.allclose(rectified_image[:nifu, :], 8.0)


def test_extract_slice_spectra():
    nifu = FRIDA_NAXIS2_IFU.value
    naxis1 = FRIDA_NAXIS1_HAWAII.value
    spectrum = np.linspace(1.0, 2.0, naxis1)
    rectified_image = np.full((nifu * FRIDA_NSLICES, naxis1), np.nan)
    # Slice index 4: outer rows with a different signal (excluded), central rows
    # (16 to 47 for nifu = 64) with the spectrum, a defective pixel and a NaN pixel
    rows_slice = np.full((nifu, naxis1), 1000.0)
    i1, i2 = nifu // 4, nifu - nifu // 4
    rows_slice[i1:i2, :] = spectrum
    rows_slice[i1 + 3, 100] = 1.0e6
    rows_slice[i1 + 5, 200] = np.nan
    rectified_image[4 * nifu : 5 * nifu, :] = rows_slice
    slice_spectra = extract_slice_spectra(rectified_image)
    assert slice_spectra.shape == (FRIDA_NSLICES, naxis1)
    assert np.allclose(slice_spectra[4], spectrum)
    # Slices not rectified: NaN
    others = np.arange(FRIDA_NSLICES) != 4
    assert np.all(np.isnan(slice_spectra[others]))


@pytest.mark.parametrize(
    "shape, fraction, match",
    [
        ((10, 10), 0.5, "shape"),
        (None, 0.0, "fraction"),
        (None, 1.5, "fraction"),
    ],
)
def test_extract_slice_spectra_invalid(shape, fraction, match):
    if shape is None:
        shape = (FRIDA_NAXIS2_IFU.value * FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII.value)
    with pytest.raises(ValueError, match=match):
        extract_slice_spectra(np.zeros(shape), fraction=fraction)


def test_expand_slice_spectra():
    nifu = FRIDA_NAXIS2_IFU.value
    naxis1 = FRIDA_NAXIS1_HAWAII.value
    slice_spectra = np.arange(FRIDA_NSLICES * naxis1, dtype=float).reshape(FRIDA_NSLICES, naxis1)
    slice_spectra[7] = np.nan
    image_spectra = expand_slice_spectra(slice_spectra)
    assert image_spectra.shape == (nifu * FRIDA_NSLICES, naxis1)
    for islice in [0, 7, FRIDA_NSLICES - 1]:
        rows = image_spectra[islice * nifu : (islice + 1) * nifu]
        assert np.array_equal(rows, np.tile(slice_spectra[islice], (nifu, 1)), equal_nan=True)
    # Round trip with extract_slice_spectra
    assert np.array_equal(extract_slice_spectra(image_spectra), slice_spectra, equal_nan=True)


def test_expand_slice_spectra_invalid_shape():
    with pytest.raises(ValueError, match="shape"):
        expand_slice_spectra(np.zeros((FRIDA_NSLICES, 10)))


def test_compute_cube_from_rectified_image_slice_order():
    """Each slice goes to the columns of its slice ID, with its flux divided among them"""
    nifu = FRIDA_NAXIS2_IFU.value
    nwidth = FRIDA_OVERSAMPLING_SLICE_WIDTH
    rectified = np.zeros((nifu * FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII.value))
    for islice in range(FRIDA_NSLICES):
        rectified[islice * nifu : (islice + 1) * nifu, :] = sliceid_from_sliceindex(islice)
    cube = compute_cube_from_rectified_image(rectified)
    assert cube.shape == (FRIDA_NAXIS1_HAWAII.value, FRIDA_NAXIS2_IFU.value, FRIDA_NAXIS1_IFU.value)
    for sliceid in range(1, FRIDA_NSLICES + 1):
        columns = cube[:, :, (sliceid - 1) * nwidth : sliceid * nwidth]
        assert np.all(columns == sliceid / nwidth)


def test_compute_cube_from_rectified_image_flux_and_nan():
    """The total flux is preserved, and a slice not rectified is NaN only in its own columns"""
    nifu = FRIDA_NAXIS2_IFU.value
    nwidth = FRIDA_OVERSAMPLING_SLICE_WIDTH
    rng = np.random.default_rng(2468)
    rectified = rng.uniform(0, 10, size=(nifu * FRIDA_NSLICES, FRIDA_NAXIS1_HAWAII.value))
    islice_nan = 3
    rectified[islice_nan * nifu : (islice_nan + 1) * nifu, :] = np.nan
    cube = compute_cube_from_rectified_image(rectified)
    np.testing.assert_allclose(np.nansum(cube), np.nansum(rectified))
    sliceid_nan = sliceid_from_sliceindex(islice_nan)
    columns_nan = np.arange((sliceid_nan - 1) * nwidth, sliceid_nan * nwidth)
    assert np.all(np.isnan(cube[:, :, columns_nan]))
    assert np.all(np.isfinite(np.delete(cube, columns_nan, axis=2)))


def test_compute_cube_from_rectified_image_invalid_shape():
    with pytest.raises(ValueError, match="Unexpected shape of rectified_image"):
        compute_cube_from_rectified_image(np.zeros((10, 10)))


def test_add_sliceid_keywords(tmp_path):
    """SLCIDnn stores the slice ID of slice number nn and survives a write/read cycle"""
    hdu = fits.ImageHDU(np.zeros((2, 2), dtype=np.float32), name="MEDSPEC")
    add_sliceid_keywords(hdu.header)
    fname = tmp_path / "test.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(fname)
    header = fits.getheader(fname, "MEDSPEC")
    sliceids = [header[f"SLCID{n:02d}"] for n in range(1, FRIDA_NSLICES + 1)]
    assert sliceids == [int(sliceid_from_sliceindex(islice)) for islice in range(FRIDA_NSLICES)]
    assert sliceids[:4] == [1, 30, 2, 29]
    assert sorted(sliceids) == list(range(1, FRIDA_NSLICES + 1))
    assert any("SLCIDnn" in str(card) for card in header["COMMENT"])
