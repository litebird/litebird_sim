# -*- encoding: utf-8 -*-
from io import StringIO
from pathlib import Path
import unittest
from typing import Type

import ducc0.healpix
import healpy as hp
import numpy as np
import numpy.testing as npt
import pytest

from litebird_sim.beam_convolution import SphericalHarmonics
from litebird_sim.grasp2alm import (
    BeamGrid,
    BeamCut,
    BeamStokesPolar,
    ticra_cut_to_alm,
    ticra_grid_to_alm,
)

REFERENCE_BEAM_FILES_PATH = Path(__file__).parent / "grasp2alm_reference"

# The GRASP grid file has been built by hand using the following Mathematica functions:
#
# toThetaPhi[az_, el_] := {Sqrt[az^2 + el^2], If[az != 0 \[Or] el != 0, ArcTan[-az, el], 0]};
# rotStokes[\[Theta]_, \[CurlyPhi]_, {i_, q_, u_, v_}] :=
#   If[\[Theta] != 0,
#    {i, q Cos[2 \[CurlyPhi]] - u Sin[2 \[CurlyPhi]],
#     q Sin[2 \[CurlyPhi]] + u Cos[2 \[CurlyPhi]], v},
#    (* No transformation is needed at the North Pole*)
#    {i, q, u, v}];
# toStokes[{E\[Theta]_, E\[CurlyPhi]_}] := {
#    Abs[E\[Theta]]^2 + Abs[E\[CurlyPhi]]^2,
#    Abs[E\[Theta]]^2 - Abs[E\[CurlyPhi]]^2,
#    2 Re[E\[Theta] * Conjugate[E\[CurlyPhi]]],
#    -2 Im[E\[CurlyPhi] * Conjugate[E\[CurlyPhi]]]
#    };
# testField[az_, el_] := {az/(20 °) + el/(40 °) \[ImaginaryJ],
#    az/(15 °) + el/(30 °) \[ImaginaryJ]};
#
# A few notes:
#
# - `toThetaPhi` converts an azimuth/elevation couple into a θ/φ pair;
# - `rotStokes` rotates the Stokes parameters referring to the (θ, φ) point
# - `toStokes` converts an electric vector into a Stokes vector (V is always zero)
# - `testField` generates an electric field (E_co, E_cx) at a specific location on the
#   far field sphere, using the azimuth/elevation coordinates
#
# The test field is computed on the following grid of values:
#
# | Azimuth | Elevation |
# |---------|-----------|
# |    −90° |      −90° |
# |    −45° |      −90° |
# |      0° |      −90° |
# |     45° |      −90° |
# |     90° |      −90° |
# |    −90° |        0° |
# |    −45° |        0° |
# |      0° |        0° |
# |     45° |        0° |
# |     90° |        0° |
# |    −90° |       90° |
# |    −45° |       90° |
# |      0° |       90° |
# |     45° |       90° |
# |     90° |       90° |

AZ_EL_GRID_GRASP_FILE_CONTENTS = """
Test header
VERSION: TICRA-EM-FIELD-V0.1
FREQUENCY_NAME: freq
FREQUENCIES [GHz]:
123.0
++++
1
1 3 2 5
0 0
-90.0 -90.0 90.0 90.0
5 3 0
-4.5   -2.25   -6 -3
-2.25  -2.25   -3 -3
 0     -2.25    0 -3
 2.25  -2.25    3 -3
 4.5   -2.25    6 -3
-4.5      0    -6  0
-2.25     0    -3  0
 0        0     0  0
 2.25     0     3  0
 4.5      0     6  0
-4.5      2.25 -6  3
-2.25     2.25 -3  3
 0        2.25  0  3
 2.25     2.25  3  3
 4.5      2.25  6  3
"""

# Each tuple in the list contains the following fields:
#  1. Azimuth [deg],
#  2. Elevation [deg],
#  3. θ [rad],
#  4. φ [rad],
#  5. E_co,
#  6. E_cx,
#  7. I in Ludwig’s third convention reference frame,
#  8. Q in Ludwig’s third convention reference frame,
#  9. U in Ludwig’s third convention reference frame,
# 10. V in Ludwig’s third convention reference frame,
# 11. I in the θ/φ reference frame,
# 12. Q in the θ/φ reference frame,
# 13. U in the θ/φ reference frame,
# 14. V in the θ/φ reference frame,

# fmt: off
AZ_EL_GRID_TEST_DATA = [
    (-90.0, -90.0, 2.22144, -0.785398, -4.5 - 2.25j, -6.0 - 3.0j, 70.3125, \
     -19.6875, 67.5, 0.0, 70.3125, -67.5, -19.6875, 0.0),
    (-45.0, -90.0, 1.7562, -1.10715, -2.25 - 2.25j, -3.0 - 3.0j, 28.125, \
     -7.875, 27.0, 0.0, 28.125, -16.875, -22.5, 0.0),
    (0.0, -90.0, 1.5708, -1.5708, 0.0 - 2.25j, 0.0 - 3.0j, 14.0625, \
     -3.9375, 13.5, 0.0, 14.0625, 3.9375, -13.5, 0.0),
    (45.0, -90.0, 1.7562, -2.03444, 2.25 - 2.25j, 3.0 - 3.0j, 28.125, \
     -7.875, 27.0, 0.0, 28.125, 26.325, -9.9, 0.0),
    (90.0, -90.0, 2.22144, -2.35619, 4.5 - 2.25j, 6.0 - 3.0j, 70.3125, \
     -19.6875, 67.5, 0.0, 70.3125, 67.5, 19.6875, 0.0),
    (-90.0, 0.0, 1.5708, 0.0, -4.5, -6.0, 56.25, -15.75, 54.0, 0.0, \
     56.25, -15.75, 54.0, 0.0),
    (-45.0, 0.0, 0.785398, 0.0, -2.25, -3.0, 14.0625, -3.9375, 13.5, 0.0, \
     14.0625, -3.9375, 13.5, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, \
     0.0),
    (45.0, 0.0, 0.785398, 3.14159, 2.25, 3.0, 14.0625, -3.9375, 13.5, \
     0.0, 14.0625, -3.9375, 13.5, 0.0),
    (90.0, 0.0, 1.5708, 3.14159, 4.5, 6.0, 56.25, -15.75, 54.0, 0.0, \
     56.25, -15.75, 54.0, 0.0),
    (-90.0, 90.0, 2.22144, 0.785398, -4.5 + 2.25j, -6.0 + 3.0j, 70.3125, \
     -19.6875, 67.5, 0.0, 70.3125, 67.5, 19.6875, 0.0),
    (-45.0, 90.0, 1.7562, 1.10715, -2.25 + 2.25j, -3.0 + 3.0j, 28.125, \
     -7.875, 27.0, 0.0, 28.125, 26.325, -9.9, 0.0),
    (0.0, 90.0, 1.5708, 1.5708, 0.0 + 2.25j, 0.0 + 3.0j, 14.0625, \
     -3.9375, 13.5, 0.0, 14.0625, 3.9375, -13.5, 0.0),
    (45.0, 90.0, 1.7562, 2.03444, 2.25 + 2.25j, 3.0 + 3.0j, 28.125, \
     -7.875, 27.0, 0.0, 28.125, -16.875, -22.5, 0.0),
    (90.0, 90.0, 2.22144, 2.35619, 4.5 + 2.25j, 6.0 + 3.0j, 70.3125, \
     -19.6875, 67.5, 0.0, 70.3125, -67.5, -19.6875, 0.0),
]
# fmt: on


def _test_value_error(text: str, beam_class: Type[BeamCut] | Type[BeamGrid]) -> None:
    txt_with_error = StringIO(text)
    txt_with_error.seek(0)
    with pytest.raises(ValueError):
        beam_class(txt_with_error)


class TestBeamCut(unittest.TestCase):
    """
    Unit tests for the BeamCut class to ensure proper handling of beam cut files and
    correct exception raising for invalid inputs.
    """

    def test_ncomp_exception(self):
        """
        Tests that the BeamCut class raises a ValueError
        for an incorrect number of components in the cut file.

        Asserts:
            Raises ValueError when the number of components (ncomp) is incorrect.
        """
        _test_value_error(
            """Test header
            -180 90 3 0 3 1 100
            1 2 3 4
            -1.0 -2.0 -3.0 -4.0
            1 1 1 1
        """,
            BeamCut,
        )

    def test_vnum_exception(self):
        """
        Tests that the BeamCut class raises a ValueError
        for an incorrect number of data points (vnum) in the cut file.

        Asserts:
            Raises ValueError when the number of data points (vnum) is incorrect.
        """
        _test_value_error(
            """Test header
            -180 90 10 0 3 1 2
            1 2 3 4
            -1.0 -2.0 -3.0 -4.0
            1 1 1 1
        """,
            BeamCut,
        )

    def test_nan_exception(self):
        """
        Tests that the BeamCut class raises a ValueError
        when the cut file contains NaN values.

        Asserts:
            Raises ValueError when the cut file contains NaN values.
        """
        _test_value_error(
            """Test header
            -180 90 3 0 3 1 2
            1 2 3 4
            -1.0 nan -3.0 -4.0
            1 1 1 1
        """,
            BeamCut,
        )

    def test_cut_reading(self):
        """
        Tests that the BeamCut class correctly reads a properly formatted cut file
        and verifies the contents.

        Asserts:
            Asserts that the header, vini, vinc, vnum, c,
            icomp, icut, ncomp, ncut, and amp
            are correctly read from the cut file.
        """
        txt = StringIO("""Test header
            -180 90 3 0 3 1 2
            1 2 3 4
            -1.0 -2.0 -3.0 -4.0
            1 1 1 1
        """)
        txt.seek(0)
        test_cut = BeamCut(txt)
        expected_amp = np.array(
            [[[(1 + 2j), (-1 - 2j), (1 + 1j)]], [[(3 + 4j), (-3 - 4j), (1 + 1j)]]]
        )
        self.assertTrue(test_cut.theta0_deg == -180.0)
        self.assertTrue(test_cut.delta_theta_deg == 90.0)
        self.assertTrue(test_cut.n_theta == 3)
        self.assertTrue(test_cut.phi_values_rad == np.array([0.0]))
        self.assertTrue(test_cut.ncomp == 2)
        self.assertTrue(test_cut.num_of_phi_cuts == 1)
        npt.assert_array_equal(test_cut.amp, expected_amp)


class TestBeamGrid(unittest.TestCase):
    """
    Unit tests for the BeamGrid class to ensure proper handling of beam grid files and
    correct exception raising for invalid inputs.
    """

    def test_input_grid_format(self):
        """
        Tests that the BeamGrid class raises a ValueError for an incorrect number for grid format in the grid file.

        Asserts:
            Raises ValueError when the grid format (ktype) is not 1.
        """
        _test_value_error("Test header\n++++\n2", BeamGrid)

    def test_nan_exception(self):
        """
        Tests that the BeamGrid class raises a ValueError
        when the grid file contains NaN values.

        Asserts:
            Raises a ValueError when the gridfile contains NaN values

        """
        _test_value_error(
            """
Test header
++++
1
1 3 2 7
0 0
0.0 0.0 360.0 90.0
2 2 0
1 1 1 1
1 Nan 1 1
1 1 1 1
1 1 1 1
""",
            BeamGrid,
        )

    def test_thetaphi_grid_reading(self):
        """
        Tests that the BeamGrid class correctly reads a
        properly formatted grid file and verifies the contents.

        Asserts:
            Asserts that the header, ktype, nset, klimit,
            icomp, ncomp, igrid, ix, iy, xs, ys, xe,
            ye, nx, ny, freq, frequnit
            are correctly read from the grid file
        """
        txt = StringIO(
            """
Test header
VERSION: TICRA-EM-FIELD-V0.1
FREQUENCY_NAME: freq
FREQUENCIES [GHz]:
119.0
++++
1
1 3 2 7
0 0
0.0 0.0 360.0 90.0
3 3 0
1 1 1 1
1 1 1 1
1 1 1 1
1 1 1 1
1 1 1 1
1 1 1 1
1 1 1 1
1 1 1 1
1 1 1 1
"""
        )

        test_grid = BeamGrid(txt)

        assert test_grid.field_component_type == 3
        assert test_grid.num_of_components == 2
        assert test_grid.grid_type == 7
        assert test_grid.ix == 0
        assert test_grid.iy == 0
        assert test_grid.xs == 0.0
        assert test_grid.ys == 0.0
        assert test_grid.xe == 360.0
        assert test_grid.ye == 90.0
        assert test_grid.nx == 3
        assert test_grid.ny == 3
        assert test_grid.frequency == 119.0
        assert test_grid.frequency_unit == "GHz"

        expected_amp = np.array(
            [
                [
                    [1.0 + 1.0j, 1.0 + 1.0j, 1.0 + 1.0j],
                    [1.0 + 1.0j, 1.0 + 1.0j, 1.0 + 1.0j],
                    [1.0 + 1.0j, 1.0 + 1.0j, 1.0 + 1.0j],
                ],
                [
                    [1.0 + 1.0j, 1.0 + 1.0j, 1.0 + 1.0j],
                    [1.0 + 1.0j, 1.0 + 1.0j, 1.0 + 1.0j],
                    [1.0 + 1.0j, 1.0 + 1.0j, 1.0 + 1.0j],
                ],
            ]
        )
        self.assertTrue(np.array_equal(test_grid.amp, expected_amp))

    def test_az_el_grid_reading(self):
        """
        Tests that the BeamGrid class correctly reads a
        properly formatted grid file and verifies the contents.

        Asserts:
            Asserts that the header, ktype, nset, klimit,
            icomp, ncomp, igrid, ix, iy, xs, ys, xe,
            ye, nx, ny, freq, frequnit
            are correctly read from the grid file
        """

        txt = StringIO(AZ_EL_GRID_GRASP_FILE_CONTENTS)

        test_grid = BeamGrid(txt)
        test_grid_polar = test_grid.to_polar(copol_axis="y")
        test_grid_rotated = test_grid_polar.convert_to_polar_basis()

        assert test_grid.field_component_type == 3
        assert test_grid.num_of_components == 2
        assert test_grid.grid_type == 5
        assert test_grid.ix == 0
        assert test_grid.iy == 0
        assert test_grid.xs == -90.0
        assert test_grid.ys == -90.0
        assert test_grid.xe == 90.0
        assert test_grid.ye == 90.0
        assert test_grid.nx == 5
        assert test_grid.ny == 3
        assert test_grid.frequency == 123.0
        assert test_grid.frequency_unit == "GHz"

        cur_x = 0
        cur_y = 0
        cur_row = 0
        for (
            az_deg,
            el_deg,
            theta_rad,
            phi_rad,
            E_co,
            E_cx,
            stokes_I,
            stokes_Q,
            stokes_U,
            stokes_V,
            stokes_I_rotated,
            stokes_Q_rotated,
            stokes_U_rotated,
            stokes_V_rotated,
        ) in AZ_EL_GRID_TEST_DATA:
            npt.assert_allclose(test_grid.amp[0, cur_x, cur_y], E_co)
            npt.assert_allclose(test_grid.amp[1, cur_x, cur_y], E_cx)

            npt.assert_allclose(test_grid_polar.stokes[0, cur_row], stokes_I)
            npt.assert_allclose(test_grid_polar.stokes[1, cur_row], stokes_Q)
            npt.assert_allclose(test_grid_polar.stokes[2, cur_row], stokes_U)
            npt.assert_allclose(test_grid_polar.stokes[3, cur_row], stokes_V)

            npt.assert_allclose(test_grid_rotated.stokes[0, cur_row], stokes_I_rotated)
            npt.assert_allclose(test_grid_rotated.stokes[1, cur_row], stokes_Q_rotated)
            npt.assert_allclose(test_grid_rotated.stokes[2, cur_row], stokes_U_rotated)
            npt.assert_allclose(test_grid_rotated.stokes[3, cur_row], stokes_V_rotated)

            cur_x += 1
            if cur_x == test_grid.nx:
                cur_x = 0
                cur_y += 1

            cur_row += 1


@pytest.mark.parametrize(
    "param",
    [
        (BeamGrid, ticra_grid_to_alm, "test.grd", "test-grid-alm.npy"),
        (BeamCut, ticra_cut_to_alm, "test.cut", "test-cut-alm.npy"),
    ],
)
def test_grasp_to_alm(param, regenerate_grasp_alm: bool):
    beam_class, function_to_test, grasp_file_name, alm_file_name = param

    nside = 128
    with (REFERENCE_BEAM_FILES_PATH / grasp_file_name).open("rt") as grasp_file:
        grasp2alm_result: SphericalHarmonics = function_to_test(
            file_obj=grasp_file,
            nside=nside,
        )

    reference_file = REFERENCE_BEAM_FILES_PATH / alm_file_name
    if regenerate_grasp_alm:
        grasp2alm_result.write_fits(
            REFERENCE_BEAM_FILES_PATH / reference_file, overwrite=True
        )
        pytest.skip("Regenerated reference file.")
    else:
        expected_result = SphericalHarmonics.read_fits(reference_file)

        assert grasp2alm_result.allclose(expected_result)


# Synthetic beams used in the tests below: an axisymmetric Gaussian whose power has a FWHM
# of GAUSS_FWHM_DEG, linearly polarized along x (E_co only, co-polar axis "x"), sampled up
# to GAUSS_THETA_MAX_DEG with a different number of samples in φ and θ.
GAUSS_FWHM_DEG = 2.0
GAUSS_THETA_MAX_DEG = 10.0
GAUSS_SIGMA_RAD = np.deg2rad(GAUSS_FWHM_DEG) / np.sqrt(8 * np.log(2))


def _gaussian_amplitude(theta_rad):
    # Amplitude of the field: the power |E|² has a width GAUSS_SIGMA_RAD
    return np.exp(-(theta_rad**2) / (4 * GAUSS_SIGMA_RAD**2))


def _gaussian_grid_text(nphi: int, ntheta: int) -> str:
    """A TICRA θ-φ grid (IGRID=7, ICOMP=3), running over φ for each θ"""
    lines = [
        "Synthetic Gaussian beam",
        "++++",
        "1",
        "1 3 2 7",
        "0 0",
        f"0.0 0.0 360.0 {GAUSS_THETA_MAX_DEG}",
        f"{nphi} {ntheta} 0",
    ]
    for theta in np.deg2rad(np.linspace(0.0, GAUSS_THETA_MAX_DEG, ntheta)):
        lines += [f"{_gaussian_amplitude(theta):.10e} 0.0 0.0 0.0"] * nphi
    return "\n".join(lines) + "\n"


def _gaussian_cut_text(nphi: int, ntheta: int) -> str:
    """TICRA cuts at nphi values of φ in [0°, 180°), each one running over θ from
    -GAUSS_THETA_MAX_DEG to GAUSS_THETA_MAX_DEG"""
    delta_theta_deg = 2 * GAUSS_THETA_MAX_DEG / (ntheta - 1)
    theta = np.deg2rad(-GAUSS_THETA_MAX_DEG + delta_theta_deg * np.arange(ntheta))
    lines = []
    for phi_deg in np.arange(nphi) * 180.0 / nphi:
        lines += [
            "Synthetic Gaussian beam",
            f"{-GAUSS_THETA_MAX_DEG} {delta_theta_deg} {ntheta} {phi_deg} 3 1 2",
        ]
        lines += [f"{_gaussian_amplitude(t):.10e} 0.0 0.0 0.0" for t in theta]
    return "\n".join(lines) + "\n"


def _decode_fields(beam_polar, offset: float):
    """Recover |E_co| - offset and |E_cx| - offset from the Stokes parameters (co-polar
    axis "x"), for fields whose two components are real and larger than ``offset``"""
    stokes_i, stokes_q = beam_polar.stokes[0], beam_polar.stokes[1]
    co = np.sqrt((stokes_i - stokes_q) / 2)
    cx = np.sqrt((stokes_i + stokes_q) / 2)
    return co - offset, cx - offset


def test_thetaphi_grid_sample_order():
    """Every sample of `BeamGrid.to_polar` must carry the field of its own coordinates"""
    nphi, ntheta, offset = 5, 4, 10.0
    phi_deg = np.linspace(0.0, 288.0, nphi)
    theta_deg = np.linspace(0.0, 3.0, ntheta)
    lines = [
        "Test",
        "++++",
        "1",
        "1 3 2 7",
        "0 0",
        "0.0 0.0 288.0 3.0",
        f"{nphi} {ntheta} 0",
    ]
    for cur_theta in theta_deg:  # the file runs over φ for each θ
        for cur_phi in phi_deg:
            lines.append(f"{cur_theta + offset} 0.0 {cur_phi + offset} 0.0")

    beam_polar = BeamGrid(StringIO("\n".join(lines) + "\n")).to_polar(copol_axis="x")
    theta_from_field, phi_from_field = _decode_fields(beam_polar, offset)

    npt.assert_allclose(
        np.rad2deg(beam_polar.theta_phi_values_rad[:, 0]), theta_from_field, atol=1e-9
    )
    npt.assert_allclose(
        np.rad2deg(beam_polar.theta_phi_values_rad[:, 1]), phi_from_field, atol=1e-9
    )


def test_cut_sample_order_and_negative_theta():
    """Every sample of `BeamCut.to_polar` must carry the field of its own coordinates,
    and the point (-θ, φ) of a cut must be placed at (θ, φ + 180°)"""
    phi_deg = [0.0, 45.0, 90.0, 135.0]
    theta_deg = np.linspace(-2.0, 2.0, 5)
    offset = 10.0
    lines = []
    for cur_phi in phi_deg:
        lines += ["Test", f"-2.0 1.0 5 {cur_phi} 3 1 2"]
        for cur_theta in theta_deg:
            lines.append(f"{cur_theta + offset} 0.0 {cur_phi + offset} 0.0")

    beam_polar = BeamCut(StringIO("\n".join(lines) + "\n")).to_polar(copol_axis="x")
    theta_from_field, phi_from_field = _decode_fields(beam_polar, offset)

    expected_theta = np.abs(theta_from_field)
    expected_phi = (
        np.where((theta_from_field < 0), phi_from_field + 180.0, phi_from_field) % 360.0
    )
    npt.assert_allclose(
        np.rad2deg(beam_polar.theta_phi_values_rad[:, 0]), expected_theta, atol=1e-9
    )
    npt.assert_allclose(
        np.rad2deg(beam_polar.theta_phi_values_rad[:, 1]), expected_phi, atol=1e-9
    )


def test_thetaphi_grid_power_and_ratio():
    """A grid with ICOMP=9 is converted, and the power follows the coordinates"""
    nphi, ntheta = 5, 4
    theta_deg = np.linspace(0.0, 3.0, ntheta)
    lines = [
        "Test",
        "++++",
        "1",
        "1 9 2 7",
        "0 0",
        "0.0 0.0 360.0 3.0",
        f"{nphi} {ntheta} 0",
    ]
    for cur_theta in theta_deg:
        lines += [f"1.0 0.0 {cur_theta + 1.0} 0.0"] * nphi

    beam_polar = BeamGrid(StringIO("\n".join(lines) + "\n")).to_polar()
    npt.assert_allclose(
        beam_polar.stokes[0],
        (np.rad2deg(beam_polar.theta_phi_values_rad[:, 0]) + 1.0) ** 2,
    )
    npt.assert_array_equal(beam_polar.stokes[1:], 0.0)


def test_unpolarized_beam_to_alm():
    """An unpolarized beam (ICOMP=9) is converted to a_ℓm: its Q and U maps are zero,
    and the solve of the spin-2 part stops at once with the exact solution, zero"""
    nphi, ntheta = 73, 101
    theta_deg = np.linspace(0.0, GAUSS_THETA_MAX_DEG, ntheta)
    lines = [
        "Test",
        "++++",
        "1",
        "1 9 2 7",
        "0 0",
        f"0.0 0.0 360.0 {GAUSS_THETA_MAX_DEG}",
        f"{nphi} {ntheta} 0",
    ]
    for cur_theta in np.deg2rad(theta_deg):
        lines += [f"1.0 0.0 {_gaussian_amplitude(cur_theta):.10e} 0.0"] * nphi

    alm = ticra_grid_to_alm(file_obj=StringIO("\n".join(lines) + "\n"), nside=64)
    assert np.abs(alm.values[0]).max() > 0.0
    npt.assert_array_equal(alm.values[1:], 0.0)


def test_map_in_polar_basis():
    """`BeamStokesPolar.to_map` returns Q and U in the polar basis of the pixel centres,
    and the unseen pixels hold `unseen_pixel_value`"""
    nside, unseen = 64, -1.0
    beam_polar = BeamGrid(StringIO(_gaussian_grid_text(nphi=91, ntheta=201))).to_polar(
        copol_axis="x"
    )
    beam_map = beam_polar.to_map(nside, unseen_pixel_value=unseen).map

    npix = 12 * nside**2
    pixel_centres = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(npix))
    seen = pixel_centres[:, 0] < np.deg2rad(GAUSS_THETA_MAX_DEG) * 0.9
    unseen_pix = pixel_centres[:, 0] > np.deg2rad(GAUSS_THETA_MAX_DEG) * 1.1

    # In Ludwig's third definition the beam has Q = -I and U = 0 everywhere
    two_phi = 2 * pixel_centres[seen, 1]
    npt.assert_allclose(
        beam_map[1, seen], -beam_map[0, seen] * np.cos(two_phi), atol=1e-12
    )
    npt.assert_allclose(
        beam_map[2, seen], beam_map[0, seen] * np.sin(two_phi), atol=1e-12
    )
    npt.assert_array_equal(beam_map[:, unseen_pix], unseen)
    assert np.all(np.isfinite(beam_map))


def test_solitary_holes_are_filled():
    """A pixel without samples whose neighbours all have samples gets their average,
    taken in the basis of the samples; the region beyond the samples stays unseen"""
    nside, unseen = 16, -5.0
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    centres = base.pix2ang(np.arange(12 * nside**2))

    # One sample at the centre of every pixel of a cap, except one pixel inside it
    hole = int(base.ang2pix(np.array([[np.deg2rad(30.0), np.deg2rad(40.0)]]))[0])
    in_cap = np.flatnonzero(centres[:, 0] < np.deg2rad(60.0))
    samples = in_cap[in_cap != hole]

    beam_polar = BeamStokesPolar(centres[samples])
    beam_polar.stokes[0] = np.cos(centres[samples, 0])
    # Polarization along the same axis everywhere, in Ludwig's third definition
    beam_polar.stokes[1] = 0.5
    beam_map = beam_polar.to_map(nside, unseen_pixel_value=unseen).map

    neighbours = base.neighbors(np.array([hole]))[0]
    neighbours = neighbours[neighbours >= 0]
    npt.assert_allclose(beam_map[0, hole], np.mean(np.cos(centres[neighbours, 0])))
    # Averaged before the rotation, then rotated at the centre of the hole
    two_phi = 2 * centres[hole, 1]
    npt.assert_allclose(beam_map[1, hole], 0.5 * np.cos(two_phi), atol=1e-14)
    npt.assert_allclose(beam_map[2, hole], -0.5 * np.sin(two_phi), atol=1e-14)

    outside = centres[:, 0] > np.deg2rad(65.0)
    npt.assert_array_equal(beam_map[:, outside], unseen)


@pytest.mark.parametrize(
    "function_to_test, text",
    [
        (ticra_grid_to_alm, _gaussian_grid_text(nphi=91, ntheta=201)),
        (ticra_cut_to_alm, _gaussian_cut_text(nphi=36, ntheta=201)),
    ],
)
def test_gaussian_beam_to_alm(function_to_test, text):
    """The a_ℓm of a Gaussian beam follow its transfer function, and the polarized
    a_ℓm of a co-polar beam have the size of the temperature ones"""
    nside, lmax = 256, 300
    alm = function_to_test(file_obj=StringIO(text), nside=nside, lmax=lmax, mmax=4)

    ells = np.arange(lmax + 1)
    expected_bl = np.exp(-ells * (ells + 1) * GAUSS_SIGMA_RAD**2 / 2)
    sel = ells[expected_bl > 0.1]
    t_m0 = alm.values[0][hp.Alm.getidx(lmax, ells, 0)].real
    bl = t_m0 / np.sqrt((2 * ells + 1) / (4 * np.pi))
    # The binning of the samples in pixels smooths the beam a little (≈ pixel window)
    npt.assert_allclose(bl[sel] / bl[0], expected_bl[sel], atol=5e-3)

    # A beam linearly polarized along one direction has its polarization at m = ±2,
    # entirely in one of the two combinations E ± iB, with the size of T at m = 0
    pol_ells = sel[sel >= 2]
    idx2 = hp.Alm.getidx(lmax, pol_ells, 2)
    e_lm, b_lm = alm.values[1][idx2], alm.values[2][idx2]
    t_l0 = np.abs(t_m0[pol_ells])
    ratios = np.sort(
        [np.abs(e_lm + 1j * b_lm) / t_l0, np.abs(e_lm - 1j * b_lm) / t_l0], axis=0
    )
    npt.assert_allclose(ratios[1], 1.0, atol=0.02)
    npt.assert_array_less(ratios[0], 0.02)
