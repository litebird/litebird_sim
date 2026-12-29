# HEAD

-   `ticra_grid_to_alm` and `ticra_cut_to_alm` return the coefficients of the beam in the file. The samples of θ-φ grids and of cuts were paired with the coordinates of other points of the grid (the coordinates ran over θ for each φ, the samples over φ for each θ); `BeamStokesPolar.to_map` binned Q and U before their rotation into the polar basis, and now bins them in the basis of the file and rotates them at the centres of the pixels; grids and cuts running over negative θ (e.g., from -θ_max to θ_max) are read as (-θ, φ) = (θ, φ + π) instead of failing in `ang2pix`; grids with `ICOMP=9` no longer fail; `BeamHealpixMap.to_alm` checks the convergence of the spin-2 solve, and accepts the exact solution of a map that is zero (reason 0, e.g., Q and U of an unpolarized beam). `BeamStokesPolar.to_map` fills the solitary empty pixels, whose neighbours all hold samples (holes left by the sample spacing), with the average of their neighbours before the rotation; larger empty regions keep `unseen_pixel_value`. The test of the reference a_ℓm now compares them (it did not check the result), and the reference files are regenerated. Reference issue: [#688](https://github.com/litebird/litebird_sim/issues/688).

-   `Imo()` uses the bundled PTEP IMO when `~/.config/litebird_imo/imo.toml` is missing, instead of raising `ValueError`, and the warning about the missing file is no longer malformed.

-   The dipole goes through a non-ideal HWP: `add_dipole_to_observations` and `Simulation.add_dipole` (new argument `hwp`) scale it by M_II and leak it into polarization through M_QI, M_UI (a 2f signal). The pencil-beam dipole uses the bolometric equation of `scan_map_in_observations` (`add_dipole` takes `hwp_angle`, `mueller_hwp`, `pol_angle_rad`, `pol_efficiency`); the convolved one uses the S-parameters of the effective beams of `MuellerConvolver` (new class `HWPBeamSParams`). An ideal HWP does not affect the dipole. `Observation.set_hwp` accepts a `NonIdealHWP` without harmonic expansion when `mueller_hwp` is a 4×4 matrix, as `scan_map_in_observations` expects (it required a single wrapped matrix). Reference issue: [#684](https://github.com/litebird/litebird_sim/issues/684).

-   `MuellerConvolver` couples the sky monopole and dipole from I to P: the spin-2 beam enters the T and V effective beams through an exact projection for ℓ < `ell_shift_min` (new parameter, default 2) and through the m-shift approximation above. The m-shift of the V row had the wrong sign. Only HWPs with non-zero M_IQ, M_IU, M_VQ, M_VU are affected. Reference issue: [#682](https://github.com/litebird/litebird_sim/issues/682).

-   New module `time_constant.py` to convolve and deconvolve the TOD with the time constant of the detectors (a one-pole low-pass filter): `convolve_time_constant`, `deconvolve_time_constant`, their `_in_observations` versions and `Simulation.convolve_time_constant`/`deconvolve_time_constant`. The time constant is in the new field `DetectorInfo.time_constant_ms` (default 0, no filtering) and can be overridden, e.g. to deconvolve with a wrong estimate. The samples close to the edges of the filter (and to samples already flagged) are flagged with the new bit `FLAG_TIME_CONSTANT`. Reference PR: [#595](https://github.com/litebird/litebird_sim/pull/595).

-   The polarization efficiency γ (`pol_efficiency`) of the detectors, i.e., a scalar cross-polar leakage, is applied by all the TOD paths: `generate_gauss_beam_alms` puts it in the polarized blms of the detectors (so the beam convolution matches `scan_map_in_observations`) and `fill_tod_with_hwp_harmonics` in the polarizer of the detector. `gauss_beam_to_alm` takes `pol_efficiency`; `cross_polar_leakage` is deprecated. Reference issue: [#675](https://github.com/litebird/litebird_sim/issues/675).

-   The check of the fields of the detectors treats a field that is `None` or `NaN` for some detector as missing, and runs before any other check: the planets check `bandcenter_ghz` (and `bandwidth_ghz` for top-hat bands) as well as `fwhm_arcmin`, the dipole checks `component`, and `scan_map_in_observations` and `add_convolved_sky_to_observations` ask each observation only for the fields of its own HWP (`mueller_hwp` only for a `NonIdealHWP`).

-   `Simulation.add_dipole` takes `apply_convolution` and `beam_alms` (the dipole convolved with the beam). The unused `band_filenames` (`Simulation.fill_tods`) and `input_sky_alms_in_galactic` (`Simulation.convolve_sky`) are deprecated; `save_tod`, which had no effect, is removed from `scan_map_in_observations` and `fill_tod_with_hwp_harmonics`. Reference PR: [#668](https://github.com/litebird/litebird_sim/pull/668).

-   `make_sanepic_gls_map` with `pointing_form="auto"` passes the angles to pysanepic also when `params.subpixel_order > 0` (before, the sub-pixel terms without a model as alm raised `ValueError`). The docs recommend `pysanepic>=0.6.5` and describe its noise-weighted binned sky model (`GLSParameters.binned_weights`).

-   **Breaking**: the pixels that cannot be solved are `UNSEEN` in the binned and destriped maps of `make_destriped_map` (they were `NaN`) and in `NobsMatrix.get_invnpp` (it was 0), as in the binner and the pair-differencing. The map-makers take the model of a sample from one function (`pointing_row`); the pair-differencing solves the 2×2 systems analytically (3.4× faster); `estimate_cond_number` is removed. Reference PR: [#666](https://github.com/litebird/litebird_sim/pull/666).

-   `Simulation` appends the report templates through one method, and the reports are written by rank 0 of the communicator of the simulation instead of `MPI_COMM_WORLD`. Reference PR: [#665](https://github.com/litebird/litebird_sim/pull/665).

-   The TOD effects check the fields of the detectors they read and the keys of the dictionaries of skies and beams for all the observations before modifying any TOD, raising a `ValueError` that names what is missing; `for_each_observation` takes `required_fields`. Reference PR: [#664](https://github.com/litebird/litebird_sim/pull/664).

-   `make_pair_differenced_map` and its `Simulation` wrappers take `flags` and `flag_mask` like the binner and the destriper; a sample enters the difference of a pair only if it is flagged in neither detector. `Simulation.make_binned_map_splits` writes the files from the named fields of the result. The files of `make_binned_map_splits` and `make_pair_differenced_map_splits` have `COORDSYS` = `GALACTIC`/`ECLIPTIC`, as those of the destriper, instead of `Galactic`/`Ecliptic`. Reference PR: [#663](https://github.com/litebird/litebird_sim/pull/663).

-   litebird_sim no longer uses the private helpers `_get_hwp_angle` (which set `obs.has_hwp`), `_get_pointings_array` and `_normalize_observations_and_pointings`; they are deprecated and kept only for BrahMap. `scan_map` and `add_convolved_sky` still accept an array or a function of pointings. `for_each_observation_with_pointings` is deprecated in favour of `observation_pointings`. Reference PR: [#662](https://github.com/litebird/litebird_sim/pull/662).

-   `make_sanepic_gls_map`, `estimate_sanepic_noise` and `compute_sanepic_beam_templates` take the pointings and the HWP angle from `ObservationPointings`, and no longer set `obs.has_hwp`. Reference PR: [#661](https://github.com/litebird/litebird_sim/pull/661).

-   `ObservationPointings` gives the pixel index (`pixel_index`), the polarization angle (`pol_angle`) or both (`pixel_index_and_pol_angle`) of one or more detectors. The binner, pair-differencing, destriper and h-maps use them instead of their own copies of the pixelization; they no longer set `obs.has_hwp`, and `get_map_making_weights` no longer writes `obs.net_ukrts`. Reference PR: [#660](https://github.com/litebird/litebird_sim/pull/660).

-   `add_convolved_sky_to_observations`, `add_dipole_to_observations`, `add_2f_to_observations`, `fill_tod_with_hwp_harmonics` and `save_simulation_for_madam` get the pointings and the HWP angle from `ObservationPointings`; `add_convolved_sky`, `add_dipole` and `fill_tod_with_hwp_harmonics` accept it as `pointings`. Fixed `fill_tod_with_hwp_harmonics` without pointings (it failed) and `save_simulation_for_madam` with a list of pointings. Pointings passed to `add_dipole_to_observations` must have three columns. Reference PR: [#659](https://github.com/litebird/litebird_sim/pull/659).

-   New class `ObservationPointings` in `observation_utilities.py`: it gives the pointings of the detectors of one observation (precomputed, computed on the fly, or passed by the caller) and its HWP angle, without writing into the observation; `observation_pointings` builds one per observation. `scan_map_in_observations` uses it, and `scan_map` accepts it as `pointings`. Reference PR: [#658](https://github.com/litebird/litebird_sim/pull/658).

-   `make_destriped_map` keeps the pixel indices, polarization angles and weights for itself instead of storing them in the observations (`keep_weights`, `keep_pixel_idx` and `keep_pol_angle_rad` still store them at the end), and restores the TOD components it sums also when an exception is raised. Reference PR: [#657](https://github.com/litebird/litebird_sim/pull/657).

-   New module `mapmaking/splits.py`: each time split name is bound to the function that builds its mask, and the map-makers validate the splits whenever they build the masks, also when called without a `Simulation`. Unknown detector splits raise instead of producing an empty map; `surveyX` is checked against the duration like `yearX`; `check_valid_splits` is defined once and no longer prints. Reference PR: [#656](https://github.com/litebird/litebird_sim/pull/656).

-   `estimate_sanepic_noise` (and `Simulation.estimate_sanepic_noise`) passes pysanepic the data of the map-making call, so that the residual is that of the whole TOD model fitted by `make_sanepic_gls_map` (with pysanepic newer than 0.6.4, [litebird/pysanepic#76](https://github.com/litebird/pysanepic/pull/76)): the gains and the dipole of the new `dipole_component` argument (required when the result has a calibration), the fitted TOD and sky templates, and the sub-pixel gradient (pointings passed as angles when the result has a gradient or a sky template as alm). Before, the dipole, the gain drifts and the templates were left in the noise spectra. Reference PR: [#654](https://github.com/litebird/litebird_sim/pull/654).

-   `make_sanepic_gls_map`, `estimate_sanepic_noise` and `compute_sanepic_beam_templates` pass pysanepic the MPI communicator of the observations instead of `MPI_COMM_WORLD`, or the new keyword-only argument `comm`; the `Simulation` methods pass their own communicator. A new MPI test checks that every map-maker sums only over the communicator of its observations. Reference PR: [#655](https://github.com/litebird/litebird_sim/pull/655).

-   `make_h_maps` and `Simulation.make_h_maps` accept `keep_maps=False` with `save_to_file=True`: each detector is written progressively, reusing one detector's accumulation buffers and retaining no completed maps. The default still returns maps in memory. `HMapsResult.filenames` lists the files written by the current process. With MPI, `HMapsResult.h_maps` contains only the detectors owned by the current process; with `save_to_file=True` all processes wait until every file is written, so the files of all the detectors can be read right after the call. The simulation wrapper also includes MPI processes without local observations in the reductions. Reference PR: [#607](https://github.com/litebird/litebird_sim/pull/607).

-   `make_h_maps` with MPI: the spin sums of a detector observed by several processes are reduced on the lowest rank observing it, which returns and saves its maps; processes without observations take part in the reductions; repeated `(n, m)` pairs no longer count the samples twice. Reference PR: [#607](https://github.com/litebird/litebird_sim/pull/607).

-   `make_destriped_map` sums its observations over their MPI communicator (via `reduction_for_observations`) instead of `MPI_COMM_WORLD`, so it gives correct maps when the observations live on a sub-communicator. `bytes_in_temporary_buffers` is no longer summed over the processes twice. Reference PR: [#653](https://github.com/litebird/litebird_sim/pull/653).

-   New module `mapmaking/reduction.py`: `reduction_for_observations` decides the MPI communicator over which a map-maker sums its observations and returns an `MpiReduction` or a `SerialReduction`. The binner and pair-differencing use it; it replaces `_get_reduction_comm`. Reference PR: [#652](https://github.com/litebird/litebird_sim/pull/652).

-   Fix six bugs found in the architecture review ([#625](https://github.com/litebird/litebird_sim/issues/625)): unknown `time_split` names raise instead of producing an empty map; `make_h_maps` uses the right detector names and accumulates hits over all the observations of a detector, and its `duration_s` is the length of the union of their time intervals; `add_2f_to_observations` reads `amplitude_2f_k` from each observation; harmonic-HWP scanning honours `component` and no longer stores uninitialised pointings in `obs.pointing_matrix`; `Simulation.fill_tods`/`convolve_sky` no longer pass the Numba thread count to ducc0; `Observation.get_pointings` forwards `nthreads`. Reference PR: [#651](https://github.com/litebird/litebird_sim/pull/651).

-   Extend `bin/run_tests.sh` with CLI flags (`--all`, `--codestyle`, `--docs`, `--notebooks`, `--unittests`, `--mpitests`, `--help`) to run any subset of the CI test suites locally, and update the GitHub Actions workflows to use it directly. Reference PR: [#623](https://github.com/litebird/litebird_sim/pull/623).

-   `Simulation.add_planets` (and the low-level `add_planets_to_observations`) adds the signal of Mars, Jupiter, Saturn, Uranus, and Neptune to the TODs: unpolarized point sources with whole-disc temperatures measured by Planck (Planck intermediate results LII) and WMAP (Weiland et al. 2011), computed at the centre of the bands or, with `bandpass_integration=True`, integrated over the bandpasses of the detectors (from the IMo, or top-hat), as in PySM 3, and seen through circular Gaussian beams. The signal is converted into the units of the TOD component. The ephemerides and the prefilter on the boresight are shared with `flag_planets` in the new module `planets.py`. Reference PR: [#590](https://github.com/litebird/litebird_sim/pull/590).

-   `Simulation.flag_planets` (and the low-level `flag_planets_in_observations` and `flag_planet`) sets `FLAG_PLANET` in `local_flags` for the samples closer than `radius_fwhm` times the FWHM of the detector to Mars, Jupiter, Saturn, Uranus, or Neptune, seen from the position of the spacecraft. The pointings of the detectors are computed only in the segments of time in which the boresight, sampled every second, is close to a planet. The number of flagged samples per planet is returned and written in the report. With `threshold_k_cmb`, only the samples where the predicted signal of the planet is larger than `threshold_k_cmb` (in K_CMB) are flagged. `bandpass_integration` is the same as in `add_planets`. Reference PR: [#590](https://github.com/litebird/litebird_sim/pull/590).

-   Flags are bitmasks of dtype `FLAG_DTYPE` (`uint16`), with one bit per reason (`FLAG_PLANET`, …) defined in the new module `flags.py`. `Observation.local_flags` and `Observation.global_flags` are `None` until somebody writes them (all samples good); `get_local_flags` and `get_global_flags` allocate them on the first write. Reference PR: [#590](https://github.com/litebird/litebird_sim/pull/590).

-   `make_binned_map`, `make_destriped_map` and the corresponding methods of `Simulation` (also the `_splits` variants) have the arguments `flags` (names of the `Observation` attributes holding the flags, as in `make_sanepic_gls_map`) and `flag_mask` (bits that exclude a sample; any nonzero flag by default). Flagged samples are excluded from the maps and, in the destriper, from the estimation of the baselines. `make_sanepic_gls_map` and `estimate_sanepic_noise` have `flag_mask` too, and skip flags set to `None`. Reference PR: [#590](https://github.com/litebird/litebird_sim/pull/590).

-   `Observation.set_n_blocks` redistributes `local_flags` and `global_flags` together with the TODs; before, they were left with the old layout. The MPI dtype of the TODs is derived from their NumPy dtype, so TODs of any numeric dtype can be redistributed. Reference PR: [#590](https://github.com/litebird/litebird_sim/pull/590).

-   Fix the HDF5 I/O of the flags: `global_flags` were read back still RLE-compressed, and `local_flags` with runs longer than the maximum value of their dtype (65535 samples for `uint16`, ~1 hour at 19 Hz) could not be read. The RLE matrices are now saved as `int64`, and the flags are read as `FLAG_DTYPE`. Reference PR: [#590](https://github.com/litebird/litebird_sim/pull/590).

-   **Breaking change**: observation time references are now explicit:
    `start_time`, `start_time_global` and `end_time_global` are renamed to
    `start_time_process`, `start_time_observation` and `end_time_observation`.
    Sample metadata follows the same naming: `n_samples_global`, `n_samples`
    and `start_sample` become `n_samples_observation`, `n_samples_process` and
    `start_sample_observation`. The old attribute names and the
    `n_samples_global`/`start_time_global` arguments of `Observation` still
    work, with a `DeprecationWarning`. HDF5 files preserve the complete-observation
    sample count and the starting index of the samples of each process; reading an MPI fragment
    allocates only its stored samples and retains its normalized sample times.
    `Observation` also accepts `start_time_simulation` (defaults to the
    observation start for standalone observations); `Simulation` sets it to
    `sim.start_time`. `PointingProvider` uses `start_time_simulation` instead of
    `start_time_global`. HWP angles and HWP wedge disturbances now keep a
    continuous phase across observation and MPI boundaries. Outputs of
    simulations split into multiple observations change. Observation HDF5 files
    use the new time names and store Astropy times as `(jd1, jd2)` with their
    scale, replacing the old MJD metadata. Files written by previous versions
    are still readable: their HWP phase stays referred to the start of each
    observation, as when they were simulated, so that the angles match the
    stored TOD.
    The `start_time_s` parameter of `HWP.get_hwp_angle()`, `HWP.add_hwp_angle()`
    and `HWP.apply_hwp_to_pointings()` is renamed to `time_from_sim_start_s`, as it
    is the time of the first sample in seconds since `start_time_simulation`;
    `IdealHWP` and `NonIdealHWP` still accept `start_time_s` as a keyword, with a
    `DeprecationWarning`.
    Time-dependent detector rotations are interpolated on the detector sample
    grid before composition with the spacecraft rotation, allowing HWP wedge
    disturbances on observations whose time grids differ from the spacecraft.
    Reference PR: [#609](https://github.com/litebird/litebird_sim/pull/609).

-   Fix the velocity of the Lissajous orbit (`compute_lissajous_pos_and_vel`, used by `spacecraft_pos_and_vel`): it used the angle `earth_ang_speed_rad_s * time0` instead of the angle of the Earth `earth_angle_rad` used for the position, so it was not the derivative of the position (errors as large as the Lissajous velocity itself). The spacecraft velocities change by ~0.12 km/s (up to ~0.16 km/s), about 0.4% of the orbital dipole; the positions do not change. Reference PR: [#621](https://github.com/litebird/litebird_sim/pull/621).

-   Fix `compute_start_and_span_for_obs`, used by `spacecraft_pos_and_vel` and `Simulation.compute_pos_and_vel`: with more than one observation in time, the span ended at the *earliest* end time of the observations instead of the latest, so the position and velocity of the spacecraft were computed only over the first observation, and `SpacecraftPositionAndVelocity.compute_velocities` kept the last velocity constant over the others. With four daily observations, the velocity of the last one was wrong by up to 1.6 km/s (~5% of the orbital velocity). Reference PR: [#620](https://github.com/litebird/litebird_sim/pull/620).

-   Fix the time of the Lissajous orbit in `spacecraft_pos_and_vel`: when the time window started after `SpacecraftOrbit.start_time` (e.g. on an MPI process that does not hold the first observation, as `Simulation.set_spacecraft_orbit` uses `sim.start_time` for the orbit), the Lissajous time was stretched or even ran backwards, giving errors up to ~84,000 km in position and ~0.06 km/s in velocity (~0.2% of the orbital dipole). Even with no offset, the Lissajous time step was `time_span_s / N` instead of `time_span_s / (N − 1)`, so the positions and velocities of single-process runs change slightly, more at the end of the window (up to ~8,000 km and ~0.005 km/s in a one-year run). `sum_lissajous_pos_and_vel` now takes the array `times_s` of the sample times since the start of the orbit instead of `start_time_s` and `end_time_s`. Reference PR: [#619](https://github.com/litebird/litebird_sim/pull/619).

-   litebird_sim logs through one logger per module (`litebird_sim.io`, `litebird_sim.simulations`, …) instead of the root logger, so applications can filter its messages by name. A module function that logs before the application has configured logging no longer calls `logging.basicConfig()` behind its back; `Simulation` still configures the root logger as before. The list defaults of `write_list_of_observations`, `read_one_observation`, `read_list_of_observations`, `save_simulation_for_madam`, `Simulation.append_to_report` and `Simulation.create_observations` are now `None`, with the same effective values, so they can no longer be shared between calls. Reference PR: [#618](https://github.com/litebird/litebird_sim/pull/618).

-   Fix a race in the generic Mueller HWP path of `scan_map`: shared temporary Stokes vectors and rotation matrices could corrupt the TOD when running with multiple Numba threads. The kernel now expands the Mueller products in scalars, so it shares no mutable state and allocates nothing per sample; this also makes it ~20× faster. Reference PR: [#606](https://github.com/litebird/litebird_sim/pull/606).

-   Fix the noise normalization of the pair-differencing map-maker: the variance of the detector difference is the sum of the two detector variances. The Q/U maps are unchanged up to roundoff, while their covariance is twice the previous value and the corresponding residual chi-square is halved. Reference PR: [#605](https://github.com/litebird/litebird_sim/pull/605).

-   Fix the beam-convolved dipole (`add_dipole` with `s_params`, `add_dipole_to_observations` with `apply_convolution=True`): the beam frame rotated by ψ in the opposite direction than in ducc0 and `add_convolved_sky`, so the dipole of beams that are not axially symmetric (elliptical, off-axis) was convolved with the beam rotated by −ψ instead of ψ. Moreover, `beam_alms` dictionaries keyed by channel now work when the channel has more than one detector, and `frequency_ghz` can be one value per detector. A new test compares the convolved dipole with a full 4π convolution by ducc0. Reference PR: [#601](https://github.com/litebird/litebird_sim/pull/601).

-   Fix the HWP state of observations read from HDF5: the reader now restores `has_hwp` from the pointing provider immediately, so map-making uses the HWP modulation without requiring a prior call to compute pointings or HWP angles. Reference PR: [#609](https://github.com/litebird/litebird_sim/pull/609).

-   Fix: with `user_seed`, the noise and the gain drifts of the detectors with the same local index were identical on all the MPI processes; `for_each_observation` now builds the generators with the communicator of the observations. Reference issue: [#585](https://github.com/litebird/litebird_sim/issues/585). Reference PR: [#586](https://github.com/litebird/litebird_sim/pull/586).

-   `make_sanepic_gls_map` (and `Simulation.make_sanepic_gls_map`) has `templates` (`{name: pysanepic.Template}`) and `template_covariance` arguments, which replace `bandpass_templates` and `bandpass_common` (not in a release): templates fitted with the maps, sky signals (e.g. `Template(sky=dfg_dnu, sum_zero=True)` for the bandpass mismatch of the foregrounds) or TOD components of the observations with the name of the template, with amplitudes per detector, common or per period, in `MapResult.templates`, and their covariance. Needs pysanepic 0.6.0 or later. Reference PR: [#600](https://github.com/litebird/litebird_sim/pull/600).

-   `compute_sanepic_beam_templates` (and `Simulation.compute_sanepic_beam_templates`) computes the beam templates of pysanepic for the observations: the pointing offsets and ellipticities of the beams as TOD components (`offset_x`, `offset_y`, `ell_plus`, `ell_cross`, the derivatives of the sky model along the axes of each detector), and returns the `pysanepic.Template` objects for `make_sanepic_gls_map`; with `pysanepic.pol_angle_template`, `fwhm_template` and `beam_parameters`, the polarization angles and beams of the detectors are fitted with the maps. Needs pysanepic 0.6.0 or later. Reference PR: [#600](https://github.com/litebird/litebird_sim/pull/600).

-   **Breaking change**: the pointings computed by litebird_sim (`get_pointings`, `precompute_pointings`, the `pointings` written by `write_observations` with `write_full_pointings=True`, …) have the longitude φ in [0, 2π), the HEALPix convention also required by ducc0, instead of (−π, π]. The directions and ψ do not change, so maps are unaffected, but code comparing φ with stored values must wrap them (e.g. with `litebird_sim.utilities.wrap_phi`). Besides, `add_convolved_sky` no longer modifies the precomputed pointings passed to it: φ is wrapped on a copy, only when needed, as `interpolate_alm` already did. Reference PR: [#596](https://github.com/litebird/litebird_sim/pull/596).

-   Add a notebook demonstrating how to use litebird_sim h-maps with SMARTIES. Reference PR: [#579](https://github.com/litebird/litebird_sim/pull/579)

-   **Breaking change**: the default `cheby_ripple_dB` of `BandPassInfo` is 0.2 dB instead of 3 dB, the same as in `bandpass_template_module.bandpass_profile` and `lowpass_chebyshev`: a ripple of 3 dB halves the transmission in band. The results of `BandPassInfo(bandtype="cheby")` without an explicit ripple change. The function `bandpass_template_module.beam_throughtput` is renamed `beam_throughput`. Reference PR: [#598](https://github.com/litebird/litebird_sim/pull/598).

-   Fix the cosine tails of `BandPassInfo` with `bandtype="top-hat-cosine"`: they covered the whole frequency range, putting one third of the weight outside the band. Now they are `bandwidth_ghz / cosine_apo_length` long, so the bandpasses of this type change. Reference PR: [#593](https://github.com/litebird/litebird_sim/pull/593).

-   litebird_sim requires ducc0 0.42.0 or later, also in `uv.lock` (multiarch wheels on x86_64, faster internal array operations, more accurate twiddle factors for shifted HEALPix rings and SHTs). Reference PR: [#591](https://github.com/litebird/litebird_sim/pull/591).

-   `write_observations` saves in each file only the quaternions that cover its observation, instead of those of the whole simulation: in a one-year simulation with daily observations, each file is ~17 MB smaller. The start time of the quaternions is saved with nanosecond precision instead of being rounded to the millisecond (times in MJD format could not be read back). Reference PR: [#594](https://github.com/litebird/litebird_sim/pull/594).

-   Fix the HWP angle of observations read from HDF5 files when they were split in time among MPI processes (`n_blocks_time > 1`): `write_observations` saves `start_time_global`, from which the HWP angle is computed, and `read_list_of_observations` uses it. Reference PR: [#597](https://github.com/litebird/litebird_sim/pull/597).

-   `make_sanepic_gls_map` (and `Simulation.make_sanepic_gls_map`) has `calibration` (a `pysanepic.CalibrationParameters`) and `dipole_component` arguments: pysanepic fits one gain per detector and period together with the maps, using as calibrator the dipole in that TOD component (e.g. filled by `add_dipole`; its orbital part sets the absolute calibration). It also passes `sky_model` (maps, or alm interpolated at the pointing: then the pointings are given to pysanepic as angles; `pointing_form` chooses between `"pixels"`, `"angles"` and `"auto"`, always in `output_coordinate_system`) to pysanepic. Needs pysanepic 0.5.0 or later. Reference PR: [#580](https://github.com/litebird/litebird_sim/pull/580).

-   `scan_map` and `fill_tod_with_hwp_harmonics` interpolate double-precision alms with `epsilon=1e-7` instead of 1e-13 when the TOD is float32, which is far below its resolution: the interpolation of the alms is ~25% faster on Galileo100 (relative change of the TOD ~1e-8). Reference PR: [#583](https://github.com/litebird/litebird_sim/pull/583).

-   `Observation.get_pointings` and `PointingProvider.get_pointings` have an `output_coordinate_system` argument: Galactic pointings are computed rotating the quaternions (`ECL_TO_GAL_QUAT`) instead of each sample. The map-makers and `scan_map` use it when the pointings are computed on the fly (~40% faster pointings in Galactic coordinates); precomputed pointings are still rotated with `rotate_coordinates_e2g`. Reference PR: [#582](https://github.com/litebird/litebird_sim/pull/582).

-   Faster `scan_map`, map-makers and `hwp_harmonics`: cos/sin from a table (`litebird_sim.utilities.cos_sin`, as in pysanepic), fewer trig calls per sample and no per-sample allocations in the Jones kernels. Kernels are 2–4 times faster (up to ~50–100 times for Jones); results change at the 1e-15 level. Reference PR: [#581](https://github.com/litebird/litebird_sim/pull/581).

-   `estimate_sanepic_noise` has `correlation` and `n_modes` arguments: the cross-spectra of the detectors of each group of the common-mode model are fitted with `n_modes` common modes plus the own noise of each detector, and `make_sanepic_gls_map` uses the result when it is passed as `noise` together with the same `correlation`. Needs pysanepic 0.4.0 or later. Reference PR: [#578](https://github.com/litebird/litebird_sim/pull/578).

-   `make_sanepic_gls_map` has a `correlation` argument, with the keys of the common-mode model of `add_noise_to_observations`: the detectors of each group of an observation are passed to pysanepic as a `DetectorGroup` with one common mode, so that the GLS maps account for the correlated noise. Needs pysanepic 0.4.0 or later. Reference PR: [#578](https://github.com/litebird/litebird_sim/pull/578).

-   `estimate_sanepic_noise` (and `Simulation.estimate_sanepic_noise`) estimates the noise spectrum of each detector from the residual of a first pysanepic map, and `make_sanepic_gls_map` accepts the result as `noise` (`{detector name: spectrum}`). Needs pysanepic 0.4.0 or later. Reference PR: [#578](https://github.com/litebird/litebird_sim/pull/578).

-   Fix the binner and the pair-differencing map-maker with `split_list_over_processes=True`: each observation is local to one process (`comm=None`) and they treated the call as serial, so every process got the map of its own observations only (the destriper was not affected). Observations now keep the communicator of the distributed list in `list_comm`, set by `Simulation.create_observations`, and the map-makers sum over it. Reference PR: [#576](https://github.com/litebird/litebird_sim/pull/576).

-   `Simulation.describe_mpi_layout()` returns a compact summary of the MPI distribution (processes, nodes, threads, blocks, and per process the observations, detectors, samples, length of the time blocks and TOD memory, with warnings for processes without data and unbalanced workloads); `create_observations` writes it to the log. Reference PR: [#576](https://github.com/litebird/litebird_sim/pull/576).

-   **Breaking change**: `make_sanepic_gls_map` needs pysanepic 0.3.0 or later, which describes the noise of each detector with a `pysanepic.OneOverFNoise` object. Reference PR: [#574](https://github.com/litebird/litebird_sim/pull/574).

-   `make_sanepic_gls_map` has a `noise_model` argument (`"toast"`, the default, or `"keshner"`) to model the 1/f spectrum with the same shape used to simulate the noise (`"keshner"` is the one generated with `engine="ducc"`). Before, pysanepic always used the toast shape. Reference PR: [#574](https://github.com/litebird/litebird_sim/pull/574).

-   `make_sanepic_gls_map` has a `flags` argument: the names of the `Observation` attributes holding flags, per detector (e.g. `"local_flags"`) or common to all detectors (e.g. `"global_flags"`). Samples with a nonzero flag are excluded from the maps by pysanepic, which fits them with unknowns of their own (the exact GLS without them). Reference PR: [#574](https://github.com/litebird/litebird_sim/pull/574).

-   Fix the conjugate gradient of the destriper, which did not converge (the search direction was overwritten at every step): with the default threshold it stopped after 1–2 steps, giving destriped maps almost equal to the binned ones, and with lower thresholds it diverged. **Breaking change**: `DestriperParameters.threshold` is now relative to the initial residual (the default, 1e-7, is unchanged), since the scale of the residuals depends on the data. Reference PR: [#575](https://github.com/litebird/litebird_sim/pull/575).

# Version 0.18.0

-   Fix the destriper possibly accepting singular pixels (e.g., with 1–2 hits) and producing wrong values there: the closed formula used to estimate the condition number loses precision on the smallest eigenvalue, and the check worked only thanks to an absolute threshold that depends on the units of the detector NETs (with weights of order 1, ~25% of the singular pixels were accepted). The destriper and the binner now share a check based on the eigenvalues computed by `np.linalg.eigvalsh`, which does not depend on the scale. Reference PR: [#573](https://github.com/litebird/litebird_sim/pull/573).

-   Fix `Observation.get_pointings` ignoring `nside_centering` when the detector is passed as an integer index (it worked only with a list or `"all"`). The map-makers and the beam convolution were not affected, as they center the pointings themselves. Reference PR: [#573](https://github.com/litebird/litebird_sim/pull/573).

-   Speed up the binner: the 3×3 matrices of each pixel are now inverted analytically, and `np.linalg.eigvalsh` is used only for the eigenvalues that decide whether a pixel is observed well enough. Solving the map-making equation at nside 512 takes 0.35 s instead of 2 s (the cost grows 4× for every doubling of nside); the pixels marked as unseen are the same, and the maps agree within roundoff. Reference PR: [#573](https://github.com/litebird/litebird_sim/pull/573).

-   Compute the HWP angle once per observation instead of once per detector in the map-makers, `scan_map` and the other functions computing the pointings on the fly (~25% less time spent on pointings). `Observation.get_pointings` and `PointingProvider.get_pointings` have a new parameter `compute_hwp_angle` (default `True`) to skip it. Reference PR: [#573](https://github.com/litebird/litebird_sim/pull/573).

-   **Breaking change**: Stop supporting Python 3.10, which reaches end of life in October 2026; the minimum is now Python 3.11. Besides the end-of-life date, 3.10 was forcing a split dependency stack: `numpy` had to be pinned to `>=2.2.6,<2.3` on 3.10 against `>=2.4.1` elsewhere, and the lock carried eleven packages at two or three versions at once, including `astropy` 6.1.7 alongside 8.0.1. The stack now resolves to a single version almost everywhere, and the `exceptiongroup` backport is no longer needed since `ExceptionGroup` is in the standard library from 3.11. Reference PR: [#555](https://github.com/litebird/litebird_sim/pull/555).

-   Use Pickle Protocol 5 wrapper around MPI communicator around MPI.COMM_WORLD to avoid errors when broadcasting of large objects. Reference PR: [#565](https://github.com/litebird/litebird_sim/pull/565).

-   Add `Observation.get_hitmap` and `Simulation.get_hitmap`, which return the number of samples falling in each Healpix pixel without running a map-maker. The pointings are computed one detector at a time, the map is in Galactic coordinates by default (like the map-makers), and `Simulation.get_hitmap` sums over all the observations and MPI processes. Reference PR: [#564](https://github.com/litebird/litebird_sim/pull/564).

-   `make_sanepic_gls_map` computes the HEALPix pixels (int32) itself and passes them to pysanepic as a `pysanepic.Pointing`; it needs pysanepic 0.1.0 or later. Reference PR: [#572](https://github.com/litebird/litebird_sim/pull/572).

-   Fix the map-makers allocating one byte per sample for *all* the observations at once with the default `time_split="full"`: the time masks are now read-only views that take no memory. In a 3-year simulation with one 75 Hz detector per MPI process and one observation per day, the binner used ~7 GB more per process (~70 GB per node). Other time splits still allocate their masks. Reference PR: [#571](https://github.com/litebird/litebird_sim/pull/571).

-   Add an interface to the [pysanepic](https://github.com/litebird/pysanepic) GLS map-maker with 1/f noise: `make_sanepic_gls_map` and `Simulation.make_sanepic_gls_map` (optional dependency); the map-maker settings are passed as a `pysanepic.GLSParameters` object. Reference PR: [#568](https://github.com/litebird/litebird_sim/pull/568).

-   Change the default of `delta_time_s` in `Simulation.set_scanning_strategy` from 60 s to 2 s: with a spin rate of 0.3 rpm, 60 s means one quaternion every 108° of spin, and the slerp interpolation gave pointing errors up to ~17 arcmin; with 2 s the error is ~1 arcsec. **Behavior change**: the spin-to-Ecliptic quaternions take 30× more memory (~1.5 GB for three years); pass `delta_time_s` explicitly to restore the old behavior. Reference issue: [#569](https://github.com/litebird/litebird_sim/issues/569). Reference PR: [#570](https://github.com/litebird/litebird_sim/pull/570).

-   Speed up `generate_spin2ecl_quaternions` when the start time is an `astropy.time.Time`: the Sun-Earth angle is now computed on a 1-hour grid and linearly interpolated (new function `interpolate_sun_earth_angles_rad`), with an error of ~1e-4 arcsec. For three years with one quaternion per minute, the time drops from 28 s to 0.5 s. This replaces the MPI parallelization proposed in [#189](https://github.com/litebird/litebird_sim/issues/189). Reference PR: [#570](https://github.com/litebird/litebird_sim/pull/570).

-   Reduce the memory used by the pointing quaternions, which caused out-of-memory errors in large simulations ([#489](https://github.com/litebird/litebird_sim/issues/489)): `prepare_pointings` now computes the boresight quaternions once and shares them among all the observations, instead of storing a full-mission copy in each of them (~6 GB less per MPI process in a one-year simulation with one observation per day). The new option `shared_memory=True` of `Simulation.set_scanning_strategy` and `Simulation.prepare_pointings` keeps a single copy of the quaternions per computing node in MPI shared memory (`SharedMemoryManager`). Reference PR: [#551](https://github.com/litebird/litebird_sim/pull/551).

-   Fix the map-makers ignoring the polarization efficiency γ (`DetectorInfo.pol_efficiency`): the binner, the destriper and the pair-differencing map-maker now use the pointing model `(1, γ cos2ψ, γ sin2ψ)`, consistently with the scanning code. BrahMap does not support γ yet: `make_brahmap_gls_map` now logs a warning when γ ≠ 1. Reference PR: [#567](https://github.com/litebird/litebird_sim/pull/567).

-   Make the on-the-fly pointing computation independent of the length of the simulation: `PointingProvider.get_pointings` now multiplies and slerps only the boresight (and detector) quaternions covering the requested samples instead of the arrays for the whole simulation. With one observation per day, the cost of each call previously grew linearly with the simulation length (quadratically overall); binning one year of data is now as fast per sample as binning one month. Reference PR: [#562](https://github.com/litebird/litebird_sim/pull/562).

-   Document the extra-galactic PySM3 presets already usable through `fg_models` (`cib1`, `tsz1`–`tsz4`, `ksz1`–`ksz3`/`ksz5`/`ksz6`, `rg1`–`rg3`: CIB, thermal/kinetic SZ, radio galaxies from WebSky/Agora/HalfDome/FLAMINGO), which were missing from `input_sky.rst`. Reference PR: [#560](https://github.com/litebird/litebird_sim/pull/560).

-   Fix `interpolate_alm` (and therefore `scan_map`/`fill_tods` with `SphericalHarmonics` input) crashing with a ducc0 "phi out of range" assertion when the alms are not in Galactic coordinates: longitudes are now wrapped into [0, 2π) before calling `ducc0.sht.synthesis_general`. Reference PR: [#563](https://github.com/litebird/litebird_sim/pull/563).

-   Fix the `Notebook Tests` workflow failing whenever the PySM3 data cache is restored through a key prefix instead of an exact match: the directory is populated but `cache-hit` stays `false`, so the clone ran against a non-empty target and exited 128. This kept every Dependabot PR red and would recur for everybody on the next `CACHE_VERSION` rotation. Reference PR: [#554](https://github.com/litebird/litebird_sim/pull/554).

-   Homogenize `nthreads` handling across the framework: every function now defaults to `nthreads: int | None = None` and resolves it via `resolve_nthreads()`/`resolve_numba_nthreads()`, removing the previous mix of `0`/`1` literal defaults and duplicated `OMP_NUM_THREADS`-reading code. Thread counts are resolved once at import time (`lbs.NUM_THREADS`, `lbs.NUMBA_NUM_THREADS`, mirroring `lbs.MPI_COMM_WORLD`) instead of on every call. Numba threads can now be tuned independently via `NUMBA_NUM_THREADS`, falling back to `OMP_NUM_THREADS`. **Behavior change**: when neither environment variable is set, threading now defaults to a single thread instead of every hardware thread available to the process, to avoid oversubscription in MPI/multi-process runs; set `OMP_NUM_THREADS` (and, if needed, `NUMBA_NUM_THREADS`) explicitly to use more than one core. Reference PR: [#550](https://github.com/litebird/litebird_sim/pull/550).

-   Extract a shared driver for the systematic-effect modules (`for_each_observation`, `for_each_observation_with_pointings`, `normalize_observations`) and rename `pointings_in_obs.py` to `observation_utilities.py`, which now collects all the helpers that operate on a collection of `Observation` objects. Noise, gain drift, non-linearity, HWP differential emission and the CMB dipole now share one place for observation normalization, per-detector RNG resolution and TOD-component indirection instead of re-implementing it each. No change to public effect interfaces. Reference PR: [#538](https://github.com/litebird/litebird_sim/pull/538).

-   Execute the example notebooks in CI on every push and render them in the documentation under “Example notebooks”, so the code shipped in `notebooks/` is guaranteed to run against the current version of the framework. Also adds an `nbstripout` pre-commit hook that keeps notebook outputs, which are what the docs render, while stripping the execution counts and kernel metadata that made notebook diffs unreadable. Reference PR: [#542](https://github.com/litebird/litebird_sim/pull/542).

-   Fix wrong output units when `bandpass_integration=True` in `input_sky` (CMB and dipole were off by a large factor because `pysm3.bandpass_unit_conversion` wasn't told the input unit), remove the resulting dead code path, and document that `cmb_ps_file` spectra are expected in $\mu K_{CMB}^2$. Fixes [#548](https://github.com/litebird/litebird_sim/issues/548). Reference PR: [#549](https://github.com/litebird/litebird_sim/pull/549).

-   Stop supporting unused MPI processes and drop `MPI_COMM_GRID` class and its attributes. Now throwing an error when `comm_size != n_blocks_det * n_blocks_time`. It fixes [#364](https://github.com/litebird/litebird_sim/issues/364), while incorporating selective changes from [#372](https://github.com/litebird/litebird_sim/pull/372) and [#427](https://github.com/litebird/litebird_sim/pull/427). Reference PR: [#539](https://github.com/litebird/litebird_sim/pull/539).

# Version 0.17.0

-   Refactor RNGHierarchy to enable tying the random number generators to detectors, remove unused bandpass normalization, use units.py methods to perform conversions between temperature and flux, automatically normalize band integrated tod to the bandwidth. [#523](https://github.com/litebird/litebird_sim/pull/523)
  
-   Capability of appling beam convolution to dipole signal [#527](https://github.com/litebird/litebird_sim/pull/527)

-   Pin `ty` and mute its Dependabot updates, fix latent type errors it flagged, repair the broken Tests badge in the README, and add a missing MPI barrier that fixes a flaky HDF5 read in `test_issue314` [#536](https://github.com/litebird/litebird_sim/pull/536)

-   Make `litebird_sim/version.py` the single source of truth for the package version; `pyproject.toml` and `docs/source/conf.py` now read from it [#537](https://github.com/litebird/litebird_sim/pull/537)

-   Add conversion from Temperature to Spectral Radiance units for the non linearity factor [#524](https://github.com/litebird/litebird_sim/pull/524)

-   Implement the ability to produce the h‑maps defined in McAllum et al. 2021b [#473](https://github.com/litebird/litebird_sim/pull/473)

-   **Breaking change**: Stop supporting NumPy 1.x and move to NumPy 2.x. Add support for Python 3.14 [#519](https://github.com/litebird/litebird_sim/pull/519)

-   **Breaking change**: Major reworking of the interfaces and handling of inputs across the framework [#479](https://github.com/litebird/litebird_sim/pull/479), in detail:

    1. Rework the handling of spherical harmonics by integrating ducc0 as the primary engine for SHT operations, including interpolation.
    2. New container for healpix maps called HealpixMap and further improvement of the class SphericalHarmonics. All the simulation modules are now only compatible with these new classes.
    3. MBs replaced by a more flexible and simple module called input_sky.
    4. Expansion of the class Units with several new functionalities. Integration with astropy and pysm3 improved.

-   Allow center pointings in get_pointings, remove _get_centered_pointings function and move its centering logic inside _get_pointings_array [#506](https://github.com/litebird/litebird_sim/pull/506)

-   Add complete HWP Jones formalism, including band integration [#499](https://github.com/litebird/litebird_sim/pull/499)

-   Fix missing parallelizations in multiple places [#521](https://github.com/litebird/litebird_sim/pull/521)

-   Refactor `input_sky.SkyGenerator` to reduce duplicated logic between channel/detector mode and frequency mode by using shared component-generation helpers for CMB, foregrounds, and dipole [#501](https://github.com/litebird/litebird_sim/pull/501)

-   Simple pair differencing map-maker [#509](https://github.com/litebird/litebird_sim/pull/509)

-   Update dependency on Ducc and Numba [#502](https://github.com/litebird/litebird_sim/pull/502)

-   Add multi-frequency support to HealpixMap and SphericalHarmonics. New option for generation of multi-frequency maps in `input_sky` [#496](https://github.com/litebird/litebird_sim/pull/496)

-   Fix normalization in the generation of gaussian beam alms [#494](https://github.com/litebird/litebird_sim/pull/494)

-   Ducc0 1/f noise generation module included [#490](https://github.com/litebird/litebird_sim/pull/490)

-   Small optimizations in beam convolver [#492](https://github.com/litebird/litebird_sim/pull/492)

-   Fixed a TypeError in Observation when `allocate_tod=False` in MPI jobs [#491](https://github.com/litebird/litebird_sim/pull/491)

-   Save memory in pointing generation [#488](https://github.com/litebird/litebird_sim/pull/488)

-   Add automatic type-checking with ty [#481](https://github.com/litebird/litebird_sim/pull/481)

-   Stop using sphinxcontrib-asciinema [#478](https://github.com/litebird/litebird_sim/pull/478)

# Version 0.16.1

-   TODs handling improved [#472](https://github.com/litebird/litebird_sim/pull/472)

-   Optimize actions and add automatic publishing [#465](https://github.com/litebird/litebird_sim/pull/465)

-   Improve caching system of CI tests [#462](https://github.com/litebird/litebird_sim/pull/462)

-   Use `uv` to manage dependencies, run and build the package [#462](https://github.com/litebird/litebird_sim/pull/462)

-   Refurbish HWP handling [#463](https://github.com/litebird/litebird_sim/pull/463), in detail:
        
    1. Create `NonIdealHWP` class.
    2. Remove `HwpSys class`.
    3. Rename `hwp_sys.py` to `hwp_harmonics.py`.
    4. Unify map scanning methods by making `hwp_harmonics.fill_tod()` a low-level method which is now executed by the high-level scan_map_in_observations.py.

-   Fix angle in hwp differential emission [#452](https://github.com/litebird/litebird_sim/pull/452)

-   New method `Imo.open_data_file` [#449](https://github.com/litebird/litebird_sim/pull/449)

-   Improved `SphericalHarmonics` class, algebra and I/O implemented [#448](https://github.com/litebird/litebird_sim/pull/448)

-   Change `hwp_angle` calculation to the complex domain [#433](https://github.com/litebird/litebird_sim/pull/433)

# Version 0.16.0

-   Add pre-commit hook to keep syntax compliant with `py3.10+` [#461](https://github.com/litebird/litebird_sim/pull/461)

-   Fix issue [#459](https://github.com/litebird/litebird_sim/issues/459)

-   Fix issue [#457](https://github.com/litebird/litebird_sim/issues/457)

-   Fix incorrect handling of HWP with precomputed pointing [#456](https://github.com/litebird/litebird_sim/pull/456)

-   Improve the documentation [#450](https://github.com/litebird/litebird_sim/pull/450)

-   Import Yusuke Takase's grasp2alm code [#447](https://github.com/litebird/litebird_sim/pull/447)

# Version 0.15.3

-   Fix the computation of HWP angles [#444](https://github.com/litebird/litebird_sim/pull/444)

-   Add low-level interface to `BrahMap` [#440](https://github.com/litebird/litebird_sim/pull/440)

-   Set Mueller matrix phases in `Hwp_sys` module as class attributes, instead of being hardcoded [#442](https://github.com/litebird/litebird_sim/pull/442)

# Version 0.15.2

-   Add more tutorials [#443](https://github.com/litebird/litebird_sim/pull/443)

# Version 0.15.1

-   Fixed s4,s5,d9,d10 and added s7 in Mbs [#437](https://github.com/litebird/litebird_sim/pull/437)

-   Make sure that the PTEP IMo, the Madam templates, and the static files required to create the HTML reports are installed properly by `pip` and enable Binder/Google Colab [#436](https://github.com/litebird/litebird_sim/pull/436)

-   Make the `HWP_sys` module able to deal with missing pixels, let the output maps to use a different NSIDE than the one of the inputs [#432](https://github.com/litebird/litebird_sim/pull/432)

-   Fix bug in the computation of pointings for the `HWP_sys` module [#429](https://github.com/litebird/litebird_sim/pull/429)

-   Upgrade PySM to 3.4.2 [#431](https://github.com/litebird/litebird_sim/pull/431)

# Version 0.15.0

-   **Breaking change**: New improved seeding strategy using `RNGHierarchy` [#414](https://github.com/litebird/litebird_sim/pull/414)

-   **Breaking change**: Drop support for Python 3.9, add support for 3.13. Note that this implies that we do no longer support TOAST2, as it does not work with Python 3.10 [#409](https://github.com/litebird/litebird_sim/pull/409)

-   **Breaking change**: The HWP and ψ angles in the HWP Systematics module have been redefined to be consistent [#377](https://github.com/litebird/litebird_sim/pull/377)

-   **Breaking change**: The two parameters `Channel` and `Mbsparams` used in `HwpSys.set_parameters()` have been renamed to `channel` and `mbs_params` [#422](https://github.com/litebird/litebird_sim/pull/422)

-   Remove extra dependencies from `pyproject.toml` [#423](https://github.com/litebird/litebird_sim/pull/423)

-   Add interpolation to `hwp_sys` [#420](https://github.com/litebird/litebird_sim/pull/420)

-   Change default ellipticity in IMo vPTEP [#419](https://github.com/litebird/litebird_sim/pull/419) and improved documentation for beam synthesis [#416](https://github.com/litebird/litebird_sim/pull/416)

-   Measure code coverage in PRs [#415](https://github.com/litebird/litebird_sim/pull/415)

-   Move map rotation from galactic to ecliptic at generation in `mbs` and test [#413](https://github.com/litebird/litebird_sim/pull/413)

-   Make actual use of `[skipci]` and `skip ci]` in commit messages [#410](https://github.com/litebird/litebird_sim/pull/410)

-   New option in `Simulation.get_sky()` for generating maps per channel, option for storing sky and beam alms in the observations [#408](https://github.com/litebird/litebird_sim/pull/408)

-   Make MPI tests more robusts and produce a “MPI” section in the output report [#405](https://github.com/litebird/litebird_sim/pull/405/)

-   Add interface to BrahMap GLS mapmaker and relative tests [#400](https://github.com/litebird/litebird_sim/pull/400).

-   Replace allreduce with Allreduce in binning.py [#407](https://github.com/litebird/litebird_sim/pull/407).

-   Function for nullifying tods in the class `Simulation` [#389](https://github.com/litebird/litebird_sim/pull/389). 

-   Save `det_idx` in HDF5 files and make MPI test fail properly [#402](https://github.com/litebird/litebird_sim/pull/402)

-   Option for centering the pointing in the beam convolution plus some reworking of the pointing API (new methods added to the class Observation) [#397](https://github.com/litebird/litebird_sim/pull/397)

-   Bug in `Simulation.get_sky()` fixed [#398](https://github.com/litebird/litebird_sim/pull/398)

-   Fix a bug in `prepare_pointings` [#396](https://github.com/litebird/litebird_sim/pull/396)

-   Deprecate `apply_hwp_to_obs()` and `HWP.add_hwp_angle()`, remove deprecated functions `Simulation.generate_spin2ecl_quaternions()` and `write_observations()`

-   Fix docstrings and type hints for `mueller_hwp` [#381](https://github.com/litebird/litebird_sim/pull/381)

-   Fix the formatting of a few docstrings [#391](https://github.com/litebird/litebird_sim/pull/391)

-   Common interface to compute pointings and detector polarization angle [#378](https://github.com/litebird/litebird_sim/pull/378)

-   Module for performing the 4π beam convolution [#338](https://github.com/litebird/litebird_sim/pull/338)

-   Make `@_profile` preserve docstrings [#371](https://github.com/litebird/litebird_sim/pull/371)

-   Upgrade Ducc0 to 0.38.0 and clarify how to compile Ducc0 from sources [#383](https://github.com/litebird/litebird_sim/pull/383), [#390](https://github.com/litebird/litebird_sim/pull/390), [#394](https://github.com/litebird/litebird_sim/pull/394)

-   Update documentation for hwp_sys and non_linearity modules [#404](https://github.com/litebird/litebird_sim/pull/404)

-   Add non-linearity coupling with hwp systematic effects [#395](https://github.com/litebird/litebird_sim/pull/395)

-   Set numba parallelization (only) in compute_signal_for_one_detector in hwp_sys [#395](https://github.com/litebird/litebird_sim/pull/395)

-   Update test_hwp_sys.py [#395](https://github.com/litebird/litebird_sim/pull/395)

-   Change hwp angle variable name in hwp_sys.py so it is cohererent with documentation [#395](https://github.com/litebird/litebird_sim/pull/395)

-   Remove the optical optical power argument from the 2f hwpss code [#395](https://github.com/litebird/litebird_sim/pull/395 )

-   Update test_hwp_diff_emiss.py [#395](https://github.com/litebird/litebird_sim/pull/395)

-   Add option to pass a seed to generate a random g_1 term in the non-linearity module [#395](https://github.com/litebird/litebird_sim/pull/395)
  
-   Fix a bug in using MPI parallelization in hwp_sys [#395](https://github.com/litebird/litebird_sim/pull/395)
 
# Version 0.14.0

-   **Breaking change**: Bug in the 1/f noise generation has been corrected. Previously, the frequency array was miscalculated due to an incorrect factor of 2 in the sample spacing passed to the SciPy function fft.rfftfreq. [#362](https://github.com/litebird/litebird_sim/pull/362). 

-   **Breaking change**: Change to the pointing API [#358](https://github.com/litebird/litebird_sim/pull/358), in detail:

    1. DetectorInfo has three new attributes: pol_angle_rad (polarization angle), pol_efficiency (polarization efficiency)and mueller_hwp (mueller matrix of the HWP).
    2. get_pointings() return only the orientation ψ of the detector, the polarization angle is a separate variable stored in the `Observation` class. The same class also handles the mueller_hwp for each detector, and it has a new bool variable `has_hwp` that is set to true if an HWP object is passed to `prepare_pointings()`.
    3. The mock vPTEP IMo has been updated accordingly.
    4. The `HWP` class has a new field called mueller, that contains the mueller matrix of the HWP.
    5. The function `scan_map()` now handles three possible algebras: (i) no HWP, (ii) ideal HWP, (iii) generic optical chain.

-   Implementation of distributing detectors across the MPI processes by grouping them according to given attributes [#334](https://github.com/litebird/litebird_sim/pull/334)

-   **Breaking change**: `PointingSys()` now requires `Observation` as an argument. And several functions to add pointing systematics are merged into `left_multiply_syst_quats()`.

-   **Breaking change**: Redefinition (ωt instead of 2ωt) of the hwp angle returned by `get_pointings()`. Change in the pointing returned by `Observation.get_pointings()`, now behaving as it was before this [commit](https://github.com/litebird/litebird_sim/pull/319/commits/b3bc3bb2049c152cc183d6cfc68f4598f5b93ec0). Documentation updated accordingly. [#340](https://github.com/litebird/litebird_sim/pull/340)

-   Restructure the manual and use a new, cleaner style [#342](https://github.com/litebird/litebird_sim/pull/342)

-   Module for including nonlinearity in the simulations [#331](https://github.com/litebird/litebird_sim/pull/331)

-   Improve the documentation of the binner and the destriper [#333](https://github.com/litebird/litebird_sim/pull/333)

-   Make the code compatible with Python 3.12 [#332](https://github.com/litebird/litebird_sim/pull/332)

-   plot_fp.py which visualizes focal plane and `DetectorInfo` is implemented. Also it can generate a dector list file by clicking visualized detectors. The function is executable by: `python -m litebird_sim.plot_fp` [#345](https://github.com/litebird/litebird_sim/pull/345)

-   Simulation.add_noise() uses self.random as default random number generator [#349](https://github.com/litebird/litebird_sim/pull/349)

-   Mbs updated, code aligned to pysm 3.4.0, CO lines included plus other new foreground models [#347](https://github.com/litebird/litebird_sim/pull/347)

# Version 0.13.0

-   **Breaking change**: new API for pointing computation [#319](https://github.com/litebird/litebird_sim/pull/319). Here is a in-depth list of all the breaking changes in this PR:

    1.  Quaternions describing the orientation of the detectors must now be encoded using a `RotQuaternion` object; plain NumPy arrays are no longer supported.
    2.  Quaternions are now computed using the function `prepare_pointings()` (low-level) and the method `Simulation.prepare_pointings()` (high-level, you should use this). Pointings are no longer kept in memory until you retrieve them using `Observation.get_pointings()`.
    3.  Pointings are no longer accessible using the field `pointings` in the `Observation` class. (Not 100% true, see below.) They are computed on the fly by the method `Observation.get_pointings()`.
    4.  The way pointings are returned differs from how they were stored before. The result of a call to `Observation.get_pointings()` is a 2-element tuple: the first element contains a `(N, 3)` NumPy array containing the colatitude θ, the longitude φ, and the orientation ψ, while the second element is an array of the angles of the HWP. Thus, the orientation angle ψ is now stored together with θ and φ.
    5.  If you want to pre-compute all the pointings instead of computing them on the fly each time you call `Observation.get_pointings()`, you can use the function `precompute_pointings()` (low-level) and the method `Simulation.precompute_pointings()` (high-level). This initializes a number of fields in each `Observation` object, but they are shaped as described in the previous point, i.e., ψ is kept in the same matrix as θ and φ.
    6.  The argument `dtype_tod` of the method `Simulation.create_observations` has become `tod_type` for consistency with other similar parameters.
    7.  The format of the HDF5 files has been slightly changed to let additional information about pointings to be stored.

    See the comments in [PR#319](https://github.com/litebird/litebird_sim/pull/319) and discussion [#312](https://github.com/litebird/litebird_sim/discussions/312) for more details.

-   Add data splits in time and detector space to destriped maps [#309](https://github.com/litebird/litebird_sim/pull/309)

-   Fix issue [#317](https://github.com/litebird/litebird_sim/issues/317)

-   Implement a time profiler [#308](https://github.com/litebird/litebird_sim/pull/308)

# Version 0.12.0

-   **Breaking change**: Disambiguate between “polarization angle” and “orientation” [#305](https://github.com/litebird/litebird_sim/pull/305). A few functions have been renamed as a consequence of this change; however, they are low-level functions that are used internally (`compute_pointing_and_polangle`, `all_compute_pointing_and_polangle`, `polarization_angle`), so external codes should be unaffected by this PR.

-   **Breaking change**: Reworking of the IO, `write_observations` and `read_observations` are now part of the class simulation [#293](https://github.com/litebird/litebird_sim/pull/293)

-   Mbs optionally returns alms instead of maps [#306](https://github.com/litebird/litebird_sim/pull/306)

-   Include the possibility to pass components to fill_tods,  add_dipole and add_noise [#302](https://github.com/litebird/litebird_sim/issues/302)

-   Add data splits in time and detector space to binned maps [#291](https://github.com/litebird/litebird_sim/pull/291)

-   Add support for partial multithreading using Numba [#276](https://github.com/litebird/litebird_sim/pull/276)

-   Fixing bug in mbs to pass general bandpass to mbs [#271](https://github.com/litebird/litebird_sim/pull/271)

-   Support for numpy.float128 made optional, this fixes importing issue on ARM architectures [#286](https://github.com/litebird/litebird_sim/pull/286)

-   Improve the documentation about noise simulations [#283](https://github.com/litebird/litebird_sim/pull/283)

-   Use libinsdb to access the IMO [#282](https://github.com/litebird/litebird_sim/pull/282)

-   Move from `flake8`/`black` to `ruff` [#281](https://github.com/litebird/litebird_sim/pull/281/)

-   New module to simulate HWP systematics [#232](https://github.com/litebird/litebird_sim/pull/232)

# Version 0.11.0

-   **Breaking change**: Change the interface to the binner, implement a new destriper, and make the dependency on TOAST optional [#260](https://github.com/litebird/litebird_sim/pull/260)

-   **Breaking change**: Drop support for Python 3.7 and 3.8 [#254](https://github.com/litebird/litebird_sim/pull/254)

-   **Breaking change**: Fix noise seed inconsistency [#256](https://github.com/litebird/litebird_sim/pull/256)

-   Be more robust when parsing UUIDs and URLs coming from the IMo [#274](https://github.com/litebird/litebird_sim/pull/274)

-   Solve typing error in destriper [#272](https://github.com/litebird/litebird_sim/pull/272)

-   Include default PTEP IMO for tests and demos [#230](https://github.com/litebird/litebird_sim/pull/230)

-   Fixed typo in timeordered.rst [#250](https://github.com/litebird/litebird_sim/pull/250)

-   Fix error in reading observation when it does not have tod field [#262](https://github.com/litebird/litebird_sim/pull/262) 

-   Bug in mbs for band integration solved [#251](https://github.com/litebird/litebird_sim/pull/251)

-   Implement a bandpass generator [#160](https://github.com/litebird/litebird_sim/pull/160), [#200](https://github.com/litebird/litebird_sim/pull/200)

# Version 0.10.0

-   Some memory optimization [#245](https://github.com/litebird/litebird_sim/pull/245)

-   Improve the docstring for `scan_map_in_observations` [#248](https://github.com/litebird/litebird_sim/pull/248)

-   New interface for `make_bin_map` in `Simulation` [#244](https://github.com/litebird/litebird_sim/pull/244)

-   Added gain drift simulation module [#243](https://github.com/litebird/litebird_sim/pull/243)

-   Enable the use of other names than `tod` when calling the TOAST2 destriper [#242](https://github.com/litebird/litebird_sim/pull/242)

-   Use Poetry instead of Pip to specify the dependencies for the documentation [#237](https://github.com/litebird/litebird_sim/pull/237)

-   Remove bandpass-related warnings [#236](https://github.com/litebird/litebird_sim/pull/236)

-   Add TOD interpolation [#233](https://github.com/litebird/litebird_sim/pull/233)

-   Improve the documentation [#231](https://github.com/litebird/litebird_sim/pull/231)

-   Mbs supports generic bandpasses and can generate solar dipole [#227](https://github.com/litebird/litebird_sim/pull/227)

-   Improve the support for multiple TODs in the same `Observation` [#225](https://github.com/litebird/litebird_sim/pull/225)


# Version 0.9.0

-   Some memory optimization in pointing production [#222](https://github.com/litebird/litebird_sim/pull/222), coordinate rotation and noise [#223](https://github.com/litebird/litebird_sim/pull/223)

-   Implement new methods in the `Simulation` class: `fill_tods`, `compute_pos_and_vel`, `add_dipole` and `add_noise` [#221](https://github.com/litebird/litebird_sim/pull/221)

-   **Breaking change**: add multiple TOD support to `describe_mpi_distribution` and make the field `MpiObservationDescr.tod_dtype` a list of strings [#220](https://github.com/litebird/litebird_sim/pull/220)

-   Add links to the manual in the example notebook [#219](https://github.com/litebird/litebird_sim/pull/219)

-   Implement new methods in the `Simulation` class: `set_scanning_strategy`, `set_instrument`, `set_hwp`, and deprecate `generate_spin2ecl_quaternions` [#217](https://github.com/litebird/litebird_sim/pull/217)

-   Add `gzip_compression` keyword to `write_observations` [#214](https://github.com/litebird/litebird_sim/pull/214)

-   Run more comprehensive tests on different TOD components [#212](https://github.com/litebird/litebird_sim/pull/212)

-   Add a link to the IMO webpage @SSDC for each entity/quantity/data file included in simulation reports [#211](https://github.com/litebird/litebird_sim/pull/211)

-   Fix issue #209 [#210](https://github.com/litebird/litebird_sim/pull/210)

-   Add flag for coordinate system choice of madam output maps [#208](https://github.com/litebird/litebird_sim/pull/208)

-   Improve support for multiple TODs [#205](https://github.com/litebird/litebird_sim/pull/205)

# Version 0.8.0

-   **Breaking change** Interface of `get_pointings` modified, new function `get_pointings_for_observation` simplifies the pointing generation for a list of observations [#198](https://github.com/litebird/litebird_sim/pull/198)

-   Ensure chronological order for Madam FITS files and make sure that exporting them to Madam works with MPI [#204](https://github.com/litebird/litebird_sim/pull/204) 

-   Properly install Madam template files [#202](https://github.com/litebird/litebird_sim/pull/202)

-   Mark installation errors for rich traceback in CI builds as non fatal [#199](https://github.com/litebird/litebird_sim/pull/199)

-   Fix bug in `make_bin_map` [#196](https://github.com/litebird/litebird_sim/pull/196)

# Version 0.7.0

-   Update and fix dependencies [#192](https://github.com/litebird/litebird_sim/pull/192)

-   Allow nnz=1 in the destriper [#191](https://github.com/litebird/litebird_sim/pull/191)

-   Improve the performance of the pointing generator [#190](https://github.com/litebird/litebird_sim/pull/190)

-   Add support for Madam (through an external call) [#186](https://github.com/litebird/litebird_sim/pull/186)

# Version 0.6.0

-   **Breaking change** The wrapper to the TOAST2 mapmaker has been fixed, and the parameter `baseline_length` was renamed to `baseline_length_s` to make clear what the measurement unit is [#182](https://github.com/litebird/litebird_sim/pull/182)

# Version 0.5.0

-   **Breaking change** New API for noise module [#151](https://github.com/litebird/litebird_sim/pull/151):

    -   Function `add_noise` has been renamed to `add_noise_to_observations`, and its parameter `noisetype` has been renamed into `noise_type` for consistency with other parameters (**breaking**)

    -   New functions `add_white_noise` and `add_one_over_f_noise` are exported (they were already implemented but were not visible)

    -   Each `Simulation` object creates random number generators (field `Simulation.random`), in a way that is safe even for MPI applications

-   **Breaking change** New API for `scan_map_in_observations` and `add_dipole_to_observations`, which now accept list of pointing matrices and simplify the parameters describing the HWP [#171](https://github.com/litebird/litebird_sim/pull/171)

-   Add a notebook to show an example of how to use the framework ([#178](https://github.com/litebird/litebird_sim/pull/178))

-   Support the production of maps in Galactic coordinates through the TOAST2 wrapper to the Madam map-maker ([#177](https://github.com/litebird/litebird_sim/pull/177))

-   Make `make_bin_map` compute pixel indices instead of requiring them as input, add support for Galactic coordinates [#176](https://github.com/litebird/litebird_sim/pull/176)

-   Use a more robust algorithm to compute pointings [#175](https://github.com/litebird/litebird_sim/pull/175)

-   Improve the documentation for the destriper [#172](https://github.com/litebird/litebird_sim/pull/172)

-   Add a high-pass filter for the noise [#169](https://github.com/litebird/litebird_sim/pull/169)

-   Upgrade NumPy from 1.20 to 1.21, Numba from 0.54 to 0.55, Rich from 6.2 to 11.0 [#152](https://github.com/litebird/litebird_sim/pull/152)

-   Add the ability to create Singularity container from branches different than `master` [#163](https://github.com/litebird/litebird_sim/pull/163)

-   Make MBS tests more robust against disappearing temporary directories [#162](https://github.com/litebird/litebird_sim/pull/162)

-   Remove NumPy's and Healpy's deprecation warnings [#158](https://github.com/litebird/litebird_sim/pull/158)

-   Use a cache to speed up CI builds [PR#147](https://github.com/litebird/litebird_sim/pull/147)

-   Create a script that fetches information about the latest release and produce a release announcement [PR#156](https://github.com/litebird/litebird_sim/pull/156)

-   Option for rotating the pointing from ecliptic to galactic coordinates in `scan_map` [#164](https://github.com/litebird/litebird_sim/pull/164)

-   Fix issue [#148](https://github.com/litebird/litebird_sim/issues/148)

# Version 0.4.0

- **Breaking change** Drop support for Python 3.6, enable Python 3.9 [#136](https://github.com/litebird/litebird_sim/pull/136)

- **Breaking change** Rename keyword `distribute` to `split_list_over_processes` in `Simulation.create_observations` [#110](https://github.com/litebird/litebird_sim/pull/110)

- **Breaking change** Switch to thermodynamic units in the MBS module [#123](https://github.com/litebird/litebird_sim/pull/123)

- Functions to write/load TODs to HDF5 files [#139](https://github.com/litebird/litebird_sim/pull/139) 

- Module for simulating hwp systematics (hwp_sys) [PR#117](https://github.com/litebird/litebird_sim/pull/117). The algebra is described in [Giardiello et al.](https://arxiv.org/abs/2106.08031)

- Fix Singularity builds [#145](https://github.com/litebird/litebird_sim/issues/145)

- Make the TOAST destriper more robust when MPI is/isn't present [#106](https://github.com/litebird/litebird_sim/pull/106)

- Option in Mbs for maps in ecliptic coordinates [#133](https://github.com/litebird/litebird_sim/pull/133)

- Module for scanning a map and filling TOD [#131](https://github.com/litebird/litebird_sim/pull/131)

# Version 0.3.0

- Spacecraft simulator and dipole computation [#122](https://github.com/litebird/litebird_sim/pull/122)

- Improve the way code is checked [#130](https://github.com/litebird/litebird_sim/pull/130)

- Fix bugs [#126](https://github.com/litebird/litebird_sim/issues/126), [#124](https://github.com/litebird/litebird_sim/issues/124), [#120](https://github.com/litebird/litebird_sim/issues/120), [#111](https://github.com/litebird/litebird_sim/pull/111)

# Version 0.2.1

- Fix bug [#107](https://github.com/litebird/litebird_sim/pull/107) [PR#108](https://github.com/litebird/litebird_sim/pull/108)

# Version 0.2.0

- White and 1/f noise generation [PR#100](https://github.com/litebird/litebird_sim/pull/100)

- Fix bug #104 [PR#105](https://github.com/litebird/litebird_sim/pull/105)

# Version 0.2.0 alpha

- Add a text-mode browser for the IMO [PR#103](https://github.com/litebird/litebird_sim/pull/103)

- Implement the tools to build a Singularity container [PR#96](https://github.com/litebird/litebird_sim/pull/96/)

- Implement an interface to the TOAST mapmaker [PR#86](https://github.com/litebird/litebird_sim/pull/86/)

- Fix issue [#101](https://github.com/litebird/litebird_sim/issues/101) (*No proper "parents" in Entry objects*) [PR#102](https://github.com/litebird/litebird_sim/pull/102)

- Make the README point to the latest version of the documentation [PR#99](https://github.com/litebird/litebird_sim/pull/99)

- Ensure that tests do not write within the source-code directory [PR#97](https://github.com/litebird/litebird_sim/pull/97)

- Add a [`STATUS.md`](https://github.com/litebird/litebird_sim/blob/be2ddfc3dfcc8d98711de72c56d8bc140bf8e7ce/STATUS.md) file showing the overall implementation status of the simulation modules [PR#87](https://github.com/litebird/litebird_sim/pull/87)

- Clarify how the IMO is used by `litebird_sim` [PR#94](https://github.com/litebird/litebird_sim/pull/94)

- Make tests run faster by using ducc0 0.8.0 [PR#92](https://github.com/litebird/litebird_sim/pull/92)

- Misc minor changes: `gitignore`, `.DS_Store`; losslessly compress some assets [PR#88](https://github.com/litebird/litebird_sim/pull/88)

- Improve the `Observation` API. Deprecate the pointing-related methods (moved to `scanning`), quantities are local by default [PR#84](https://github.com/litebird/litebird_sim/pull/84)

- Permit to use pre-allocated buffers when generating quaternions and pointing angles [PR#83](https://github.com/litebird/litebird_sim/pull/83)

- Add support for PySM3 in new class `Mbs` [PR#76](https://github.com/litebird/litebird_sim/pull/76)

- Add the parameter `include_git_diff` in `Simulation.flush()` [PR#81](https://github.com/litebird/litebird_sim/pull/81)

- Add the ability to specify the size of the floating-point type used in `Observation` objects [PR#79](https://github.com/litebird/litebird_sim/pull/79)

- Simple bin map-maker [PR#73](https://github.com/litebird/litebird_sim/pull/73)

- Use SI units in class `SpinningScanningStrategy` (**breaking change**) [PR#69](https://github.com/litebird/litebird_sim/pull/69)

- Use dataclasses, rename `Detector` to `DetectorInfo` and `Instrument` to `InstrumentInfo` (**breaking change**) [PR#60](https://github.com/litebird/litebird_sim/pull/60)

- Improve the docs [PR#72](https://github.com/litebird/litebird_sim/pull/72), [PR#82](https://github.com/litebird/litebird_sim/pull/82)

- Code cleanups [PR#71](https://github.com/litebird/litebird_sim/pull/71)

- Improve the README [PR#70](https://github.com/litebird/litebird_sim/pull/70)

- [Fix issue #61](https://github.com/litebird/litebird_sim/pull/62)

# Version 0.1.0

- First release
