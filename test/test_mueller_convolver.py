# -*- encoding: utf-8 -*-

import healpy as hp
import numpy as np
import pytest

from litebird_sim.beam_synthesis import gauss_beam_to_alm
from litebird_sim.mueller_convolver import MuellerConvolver


def _signal(slm, blm, mueller, lmax, ptg, alpha, **kwargs):
    conv = MuellerConvolver(
        slm=slm,
        blm=blm,
        mueller=mueller,
        lmax=lmax,
        kmax=2,
        single_precision=False,
        epsilon=1e-10,
        **kwargs,
    )
    return conv.signal(ptg=ptg, alpha=alpha, strict_typing=False)


def _gauss_blm(lmax, fwhm_deg, psi_pol_rad=0.0):
    """Gaussian TEB beam padded with an empty V component."""
    teb = gauss_beam_to_alm(lmax, 2, np.deg2rad(fwhm_deg), psi_pol_rad=psi_pol_rad)
    blm = np.zeros((4, teb.values.shape[1]), dtype=np.complex128)
    blm[:3] = teb.values
    return blm


def _random_pointings(rng, n):
    ptg = np.column_stack(
        [
            rng.uniform(0.2, np.pi - 0.2, n),
            rng.uniform(0.0, 2 * np.pi, n),
            rng.uniform(0.0, 2 * np.pi, n),
        ]
    )
    return ptg, rng.uniform(0.0, 2 * np.pi, n)


def _non_ideal_hwp():
    mueller = np.diag([1.0, 1.0, -1.0, -1.0])
    mueller[0, 1], mueller[1, 0] = 0.03, 0.02
    mueller[0, 2], mueller[2, 0] = 0.01, 0.015
    mueller[3, 1], mueller[1, 3] = 0.02, 0.01
    return mueller


def test_perfect_polarizer_monopole():
    # Example of issue #682: Q-sensitive pencil beam, perfect polarizer and a
    # uniform unpolarized sky. The response must be modulated as cos(2 alpha);
    # the reference includes the truncation of the pencil beam at lmax.
    lmax = 64
    ell = np.arange(lmax + 1)
    norm = np.sqrt((2 * ell + 1) / (4 * np.pi))
    blm = np.zeros((3, hp.Alm.getsize(lmax, 2)), dtype=np.complex128)
    blm[0, : lmax + 1] = norm
    blm[1, hp.Alm.getidx(lmax, ell[2:], 2)] = -norm[2:] / 2
    blm[2] = 1j * blm[1]
    slm = np.zeros((3, hp.Alm.getsize(lmax)), dtype=np.complex128)
    slm[0, 0] = np.sqrt(4 * np.pi)
    mueller = np.zeros((4, 4))
    mueller[:2, :2] = 1.0

    alpha = np.deg2rad([0.0, 45.0, 90.0])
    signal = _signal(slm, blm, mueller, lmax, np.tile([1.0, 0.0, 0.0], (3, 1)), alpha)

    expected = 1 + (1 + 2 * (-1) ** lmax / (lmax + 1)) * np.cos(2 * alpha)
    np.testing.assert_allclose(signal, expected, rtol=0, atol=1e-8)


def test_monopole_leakage_gaussian_beam():
    # A uniform I sky leaks into the 2f signal through M_QI of the HWP;
    # for a Gaussian beam with unit polarization efficiency the amplitude of
    # the 2f modulation equals M_QI (the beam integrates to 1).
    lmax = 512
    leakage = 0.03
    blm = _gauss_blm(lmax, fwhm_deg=2.0)
    slm = np.zeros((4, hp.Alm.getsize(lmax)), dtype=np.complex128)
    slm[0, 0] = np.sqrt(4 * np.pi)
    mueller = np.eye(4)
    mueller[1, 0] = mueller[0, 1] = leakage

    alpha = np.linspace(0.0, np.pi, 8, endpoint=False)
    ptg = np.tile([1.0, 0.5, 0.0], (len(alpha), 1))
    signal = _signal(slm, blm, mueller, lmax, ptg, alpha)

    amp_2f = 2 * np.abs(np.mean(signal * np.exp(-2j * alpha)))
    np.testing.assert_allclose(np.mean(signal), 1.0, rtol=1e-6)
    np.testing.assert_allclose(amp_2f, leakage, rtol=1e-5)


def test_intensity_and_circular_polarization_are_symmetric():
    # T and V are both spin 0: swapping the I and V columns of the Mueller
    # matrix and the I and V components of the sky must give the same signal.
    lmax = 128
    rng = np.random.default_rng(1234)
    np.random.seed(1234)
    blm = _gauss_blm(lmax, fwhm_deg=5.0, psi_pol_rad=0.3)
    cl = np.zeros(lmax + 1)
    cl[2:] = 1.0
    alm = hp.synalm(cl, lmax=lmax, new=True)

    sky_i = np.zeros((4, hp.Alm.getsize(lmax)), dtype=np.complex128)
    sky_i[0] = alm
    sky_v = np.zeros_like(sky_i)
    sky_v[3] = alm
    mueller_i = _non_ideal_hwp()
    mueller_v = mueller_i.copy()
    mueller_v[:, [0, 3]] = mueller_i[:, [3, 0]]

    ptg, alpha = _random_pointings(rng, 100)
    signal_i = _signal(sky_i, blm, mueller_i, lmax, ptg, alpha)
    signal_v = _signal(sky_v, blm, mueller_v, lmax, ptg, alpha)

    np.testing.assert_allclose(signal_v, signal_i, rtol=0, atol=1e-10)


def test_exact_projection_converges_to_shift():
    # For a narrow beam, the exact spin-2 -> spin-0 projection at l >= 2 differs
    # from the m-shift approximation only by O(fwhm^2)
    lmax = 512
    rng = np.random.default_rng(42)
    np.random.seed(42)
    blm = _gauss_blm(lmax, fwhm_deg=2.0, psi_pol_rad=0.3)
    cl = np.zeros(lmax + 1)
    cl[2:] = 1.0
    slm = np.array([hp.synalm(cl, lmax=lmax, new=True) for _ in range(4)])

    ptg, alpha = _random_pointings(rng, 100)
    mueller = _non_ideal_hwp()
    shifted = _signal(slm, blm, mueller, lmax, ptg, alpha)
    exact = _signal(slm, blm, mueller, lmax, ptg, alpha, ell_shift_min=lmax + 1)

    rel_diff = np.max(np.abs(exact - shifted)) / np.max(np.abs(shifted))
    assert 0 < rel_diff < 1e-3


def test_ideal_hwp_does_not_use_projection():
    # An ideal HWP does not mix the spin-2 beam into T and V, so the result
    # cannot depend on ell_shift_min
    lmax = 64
    rng = np.random.default_rng(7)
    np.random.seed(7)
    blm = _gauss_blm(lmax, fwhm_deg=10.0)
    cl = np.ones(lmax + 1)
    slm = np.array([hp.synalm(cl, lmax=lmax, new=True) for _ in range(4)])

    ptg, alpha = _random_pointings(rng, 50)
    mueller = np.diag([1.0, 1.0, -1.0, -1.0])
    np.testing.assert_array_equal(
        _signal(slm, blm, mueller, lmax, ptg, alpha),
        _signal(slm, blm, mueller, lmax, ptg, alpha, ell_shift_min=lmax + 1),
    )


@pytest.mark.parametrize("ell_shift_min", [0, 1, 66])
def test_invalid_ell_shift_min(ell_shift_min):
    lmax = 64
    blm = _gauss_blm(lmax, fwhm_deg=10.0)
    slm = np.zeros((4, hp.Alm.getsize(lmax)), dtype=np.complex128)
    with pytest.raises(ValueError, match="ell_shift_min"):
        MuellerConvolver(
            slm=slm,
            blm=blm,
            mueller=np.eye(4),
            lmax=lmax,
            kmax=2,
            ell_shift_min=ell_shift_min,
        )
