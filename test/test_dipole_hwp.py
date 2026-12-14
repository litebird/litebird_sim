# -*- encoding: utf-8 -*-
"""Dipole with a non-ideal HWP (issue #684)."""

import numpy as np
import pytest

import litebird_sim as lbs
from litebird_sim.scan_map import scan_map_generic_hwp_for_one_detector

IDEAL_MUELLER = np.diag([1.0, 1.0, -1.0, -1.0])


def _non_ideal_mueller(rng):
    """An ideal HWP plus dense perturbations of a few percent, M_II != 1"""
    return IDEAL_MUELLER + 0.03 * rng.standard_normal((4, 4))


def _random_inputs(rng, n_det=2, n_samples=300):
    pointings = np.empty((n_det, n_samples, 3))
    pointings[..., 0] = np.arccos(rng.uniform(-1, 1, (n_det, n_samples)))
    pointings[..., 1] = rng.uniform(0, 2 * np.pi, (n_det, n_samples))
    pointings[..., 2] = rng.uniform(0, 2 * np.pi, (n_det, n_samples))
    velocity = rng.normal(0, 30.0, (n_samples, 3)) + np.array([0.0, 370.0, 0.0])
    hwp_angle = rng.uniform(0, 2 * np.pi, n_samples)
    return pointings, velocity, hwp_angle


@pytest.mark.parametrize(
    "dipole_type", [lbs.DipoleType.LINEAR, lbs.DipoleType.TOTAL_FROM_LIN_T]
)
def test_pencil_dipole_hwp_matches_scan_map(dipole_type):
    rng = np.random.default_rng(684)
    n_det = 2
    pointings, velocity, hwp_angle = _random_inputs(rng, n_det)
    frequency_ghz = np.array([140.0, 280.0])
    mueller_hwp = np.array([_non_ideal_mueller(rng) for _ in range(n_det)])
    pol_angle_rad = np.array([0.3, 1.2])
    pol_efficiency = np.array([0.98, 0.9])

    # The dipole without HWP, then through the generic-HWP bolometric equation
    dipole = np.zeros((n_det, pointings.shape[1]))
    lbs.add_dipole(dipole, pointings, velocity, lbs.T_CMB_K, frequency_ghz, dipole_type)
    expected = np.zeros_like(dipole)
    zeros = np.zeros(pointings.shape[1])
    for d in range(n_det):
        scan_map_generic_hwp_for_one_detector(
            tod_det=expected[d],
            input_T=dipole[d],
            input_Q=zeros,
            input_U=zeros,
            orientation_telescope=pointings[d, :, 2],
            pol_angle_det=pol_angle_rad[d],
            pol_eff_det=pol_efficiency[d],
            hwp_angle=hwp_angle,
            mueller_hwp=mueller_hwp[d],
        )

    tod = np.zeros_like(dipole)
    lbs.add_dipole(
        tod,
        pointings,
        velocity,
        lbs.T_CMB_K,
        frequency_ghz,
        dipole_type,
        hwp_angle=hwp_angle,
        mueller_hwp=mueller_hwp,
        pol_angle_rad=pol_angle_rad,
        pol_efficiency=pol_efficiency,
    )

    np.testing.assert_allclose(tod, expected, rtol=1e-12, atol=1e-18)
    # The HWP does change the signal
    assert np.max(np.abs(tod - dipole)) > 1e-2 * np.max(np.abs(dipole))


def test_pencil_dipole_ideal_hwp_unchanged():
    rng = np.random.default_rng(1)
    pointings, velocity, hwp_angle = _random_inputs(rng)
    args = (pointings, velocity, lbs.T_CMB_K, np.array([140.0, 140.0]))
    dipole_type = lbs.DipoleType.TOTAL_FROM_LIN_T

    reference = np.zeros(pointings.shape[:2])
    lbs.add_dipole(reference, *args, dipole_type)

    tod = np.zeros_like(reference)
    lbs.add_dipole(
        tod,
        *args,
        dipole_type,
        hwp_angle=hwp_angle,
        mueller_hwp=np.array([IDEAL_MUELLER, IDEAL_MUELLER]),
        pol_angle_rad=np.array([0.1, 0.7]),
        pol_efficiency=np.ones(2),
    )
    np.testing.assert_allclose(tod, reference, rtol=1e-14, atol=0)


@pytest.mark.parametrize("missing", ["hwp_angle", "pol_angle_rad", "pol_efficiency"])
def test_pencil_dipole_hwp_missing_inputs(missing):
    rng = np.random.default_rng(2)
    pointings, velocity, hwp_angle = _random_inputs(rng)
    kwargs = dict(
        hwp_angle=hwp_angle,
        mueller_hwp=np.array([IDEAL_MUELLER, IDEAL_MUELLER]),
        pol_angle_rad=np.zeros(2),
        pol_efficiency=np.ones(2),
    )
    del kwargs[missing]
    with pytest.raises(ValueError, match=missing):
        lbs.add_dipole(
            np.zeros(pointings.shape[:2]),
            pointings,
            velocity,
            lbs.T_CMB_K,
            np.array([140.0, 140.0]),
            lbs.DipoleType.LINEAR,
            **kwargs,
        )


def _random_polarized_beam(rng, lmax, mmax):
    """A random real (T, E, B) beam with unit integral"""
    import healpy as hp

    n = hp.Alm.getsize(lmax, mmax)
    blm = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
    m0 = hp.Alm.getidx(lmax, np.arange(lmax + 1), 0)
    blm[:, m0] = blm[:, m0].real
    blm[0, 0] = 1.0 / np.sqrt(4.0 * np.pi)
    return lbs.SphericalHarmonics(values=blm, lmax=lmax, mmax=mmax)


@pytest.mark.parametrize(
    "dipole_type", [lbs.DipoleType.LINEAR, lbs.DipoleType.CUBIC_FROM_LIN_T]
)
def test_convolved_dipole_hwp_matches_mueller_convolver(dipole_type):
    """For a fixed velocity, the dipole sky has only ℓ ≤ 3 modes: its convolution
    by MuellerConvolver (exact for ℓ < ell_shift_min = 4) must match the moment
    expansion with the S-parameters of the effective beams. The beam has m up
    to 8 and polarized power up to ℓ = 16, which enter the exact I → P coupling
    at ℓ ≤ 3."""
    import healpy as hp
    from litebird_sim.mueller_convolver import MuellerConvolver

    rng = np.random.default_rng(6840)
    lmax, kmax, nside, n_samples = 16, 8, 32, 200
    t_cmb_k, frequency_ghz = lbs.T_CMB_K, 140.0
    beam = _random_polarized_beam(rng, lmax, kmax)
    mueller = _non_ideal_mueller(rng)

    beta = np.array([0.3, -0.5, 0.8]) * 3e-3
    velocity = np.tile(beta * lbs.C_LIGHT_KM_OVER_S, (n_samples, 1))
    beta_dot_n = beta @ np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))
    if dipole_type == lbs.DipoleType.LINEAR:
        sky = t_cmb_k * beta_dot_n
    else:
        x = lbs.H_OVER_K_B * frequency_ghz * 1e9 / t_cmb_k
        q_x = 0.5 * x * (np.exp(x) + 1) / (np.exp(x) - 1)
        r_x = x**2 * (np.exp(2 * x) + 4 * np.exp(x) + 1) / (6 * (np.exp(x) - 1) ** 2)
        sky = t_cmb_k * (beta_dot_n + q_x * beta_dot_n**2 + r_x * beta_dot_n**3)
    slm = np.zeros((3, hp.Alm.getsize(lmax)), dtype=np.complex128)
    slm[0] = hp.map2alm(sky, lmax=lmax, iter=10)

    pointings, _, hwp_angle = _random_inputs(rng, n_det=1, n_samples=n_samples)

    convolver = MuellerConvolver(
        slm=slm,
        blm=beam.values,
        mueller=mueller,
        lmax=lmax,
        kmax=kmax,
        single_precision=False,
        epsilon=1e-12,
        ell_shift_min=4,
    )
    expected = convolver.signal(ptg=pointings[0], alpha=hwp_angle, strict_typing=True)

    tod = np.zeros((1, n_samples))
    lbs.add_dipole(
        tod,
        pointings,
        velocity,
        t_cmb_k=t_cmb_k,
        frequency_ghz=[frequency_ghz],
        dipole_type=dipole_type,
        s_params=lbs.HWPBeamSParams.from_beam_alm(beam, mueller),
        hwp_angle=hwp_angle,
    )

    np.testing.assert_allclose(tod[0], expected, rtol=0, atol=1e-10 * t_cmb_k)


def test_convolved_dipole_ideal_hwp_unchanged():
    rng = np.random.default_rng(3)
    beam = _random_polarized_beam(rng, 12, 6)
    pointings, velocity, hwp_angle = _random_inputs(rng, n_det=1)
    args = (pointings, velocity, lbs.T_CMB_K, [140.0], lbs.DipoleType.CUBIC_FROM_LIN_T)

    reference = np.zeros((1, pointings.shape[1]))
    lbs.add_dipole(reference, *args, s_params=lbs.BeamSParams.from_beam_alm(beam))

    tod = np.zeros_like(reference)
    lbs.add_dipole(
        tod,
        *args,
        s_params=lbs.HWPBeamSParams.from_beam_alm(beam, IDEAL_MUELLER),
        hwp_angle=hwp_angle,
    )
    np.testing.assert_allclose(tod, reference, rtol=1e-12, atol=1e-12 * lbs.T_CMB_K)


def test_convolved_dipole_hwp_input_errors():
    rng = np.random.default_rng(4)
    beam = _random_polarized_beam(rng, 12, 6)
    pointings, velocity, hwp_angle = _random_inputs(rng, n_det=1)
    args = (np.zeros((1, pointings.shape[1])), pointings, velocity, lbs.T_CMB_K)
    hwp_s_params = lbs.HWPBeamSParams.from_beam_alm(beam, IDEAL_MUELLER)

    with pytest.raises(ValueError, match="hwp_angle"):
        lbs.add_dipole(*args, [140.0], lbs.DipoleType.LINEAR, s_params=hwp_s_params)

    with pytest.raises(ValueError, match="mueller_hwp"):
        lbs.add_dipole(
            *args,
            [140.0],
            lbs.DipoleType.LINEAR,
            s_params=hwp_s_params,
            hwp_angle=hwp_angle,
            mueller_hwp=np.array([IDEAL_MUELLER]),
            pol_angle_rad=np.zeros(1),
            pol_efficiency=np.ones(1),
        )


@pytest.mark.parametrize("apply_convolution", [False, True])
def test_dipole_hwp_through_observations(tmp_path, apply_convolution):
    """Simulation.add_dipole takes the Mueller matrices, the polarization
    angles and efficiencies and the HWP angle of a non-ideal HWP from the
    observation, as a direct call of add_dipole. The HWP goes through the
    usual path: DetectorInfo.mueller_hwp and Simulation.set_hwp"""
    from astropy.time import Time

    rng = np.random.default_rng(5)
    muellers = [_non_ideal_mueller(rng) for _ in range(2)]
    sim = lbs.Simulation(
        base_path=tmp_path / "simulation_dir",
        start_time=Time("2020-01-01T00:00:00"),
        duration_s=100.0,
        random_seed=12345,
    )
    sim.create_observations(
        detectors=[
            lbs.DetectorInfo(
                name=name,
                channel="ch",
                sampling_rate_hz=1,
                bandcenter_ghz=100.0,
                pol_angle_rad=angle,
                pol_efficiency=0.95,
                mueller_hwp=mueller,
            )
            for name, angle, mueller in (
                ("A", 0.2, muellers[0]),
                ("B", 1.1, muellers[1]),
            )
        ],
    )
    sim.set_hwp(
        lbs.NonIdealHWP(
            ang_speed_radpsec=1.0,
            harmonic_expansion=False,
            calculus=lbs.HWPFormalism.MUELLER,
        )
    )
    sim.set_scanning_strategy(
        lbs.SpinningScanningStrategy(
            spin_sun_angle_rad=0.785_398_163_397_448_3,
            precession_rate_hz=8.664_850_513_998_931e-05,
            spin_rate_hz=0.000_833_333_333_333_333_4,
            start_time=sim.start_time,
        ),
        delta_time_s=60,
    )
    sim.set_instrument(
        lbs.InstrumentInfo(
            boresight_rotangle_rad=0.0,
            spin_boresight_angle_rad=0.872_664_625_997_164_8,
            spin_rotangle_rad=3.141_592_653_589_793,
        )
    )
    sim.prepare_pointings()
    sim.precompute_pointings()

    obs = sim.observations[0]
    beam = _random_polarized_beam(rng, 12, 6)
    dipole_type = lbs.DipoleType.QUADRATIC_FROM_LIN_T

    kwargs = dict(apply_convolution=True, beam_alms=beam) if apply_convolution else {}
    sim.add_dipole(dipole_type=dipole_type, append_to_report=False, **kwargs)
    pos_vel = sim.pos_and_vel

    velocity = pos_vel.compute_velocities(
        time0=obs.start_time_process,
        delta_time_s=obs.get_delta_time().value,
        num_of_samples=obs.n_samples,
    )
    if apply_convolution:
        direct = dict(
            s_params={
                name: lbs.HWPBeamSParams.from_beam_alm(beam, mueller)
                for name, mueller in zip(("A", "B"), obs.mueller_hwp)
            },
            input_detector_names=["A", "B"],
        )
    else:
        direct = dict(
            mueller_hwp=obs.mueller_hwp,
            pol_angle_rad=obs.pol_angle_rad,
            pol_efficiency=obs.pol_efficiency,
        )
    expected = np.zeros_like(obs.tod)
    lbs.add_dipole(
        expected,
        obs.pointing_matrix,
        velocity,
        lbs.T_CMB_K,
        obs.bandcenter_ghz,
        dipole_type,
        hwp_angle=obs.hwp_angle,
        **direct,
    )

    np.testing.assert_allclose(obs.tod, expected, rtol=1e-12, atol=0)
    assert np.any(expected != 0)


def test_convolved_dipole_hwp_matches_pencil_for_gaussian_beam():
    """For a symmetric Gaussian beam whose polarizer is the one of the
    pencil-beam detector, the convolved linear dipole is the pencil-beam one
    smoothed by b_1 = exp(-σ²), leakage included: this checks that the beam
    convolution and scan_map share the conventions of the polarization angle,
    of the polarization efficiency and of the HWP angle"""
    rng = np.random.default_rng(7)
    pointings, velocity, hwp_angle = _random_inputs(rng, n_det=1)
    pol_angle, pol_efficiency, fwhm_rad = 0.4, 0.9, np.deg2rad(2.0)
    mueller = IDEAL_MUELLER.copy()
    mueller[0, 0], mueller[1, 0], mueller[2, 0] = 0.98, 0.02, -0.01
    beam = lbs.gauss_beam_to_alm(
        lmax=300,
        mmax=6,
        fwhm_rad=fwhm_rad,
        psi_pol_rad=pol_angle,
        pol_efficiency=pol_efficiency,
    )
    args = (pointings, velocity, lbs.T_CMB_K, [140.0], lbs.DipoleType.LINEAR)

    pencil = np.zeros((1, pointings.shape[1]))
    lbs.add_dipole(
        pencil,
        *args,
        hwp_angle=hwp_angle,
        mueller_hwp=mueller[None],
        pol_angle_rad=np.array([pol_angle]),
        pol_efficiency=np.array([pol_efficiency]),
    )
    convolved = np.zeros_like(pencil)
    lbs.add_dipole(
        convolved,
        *args,
        s_params=lbs.HWPBeamSParams.from_beam_alm(beam, mueller),
        hwp_angle=hwp_angle,
    )

    sigma2 = (fwhm_rad / np.sqrt(8 * np.log(2))) ** 2
    np.testing.assert_allclose(
        convolved, np.exp(-sigma2) * pencil, rtol=0, atol=1e-8 * np.abs(pencil).max()
    )
