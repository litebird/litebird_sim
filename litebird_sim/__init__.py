import numba

from litebird_sim.mapmaking import (
    make_binned_map,
    make_brahmap_gls_map,
    make_sanepic_gls_map,
    estimate_sanepic_noise,
    compute_sanepic_beam_templates,
    check_valid_splits,
    BinnerResult,
    make_destriped_map,
    DestriperParameters,
    DestriperResult,
    ExternalDestriperParameters,
    load_h_maps_from_file,
    make_h_maps,
    HMapsResult,
    make_pair_differenced_map,
    PairDifferencingResult,
)
from .bandpasses import BandPassInfo
from .beam_convolution import (
    add_convolved_sky_to_one_detector,
    add_convolved_sky,
    add_convolved_sky_to_observations,
    BeamConvolutionParameters,
)
from .beam_synthesis import (
    gauss_beam_to_alm,
    generate_gauss_beam_alms,
    gauss_bl,
)
from .compress import (
    rle_compress,
    rle_decompress,
)
from .constants import (
    ARCMIN_TO_RAD,
    C_LIGHT_KM_OVER_S,  # Updated name
    H_OVER_K_B,
    T_CMB_K,
    SOLAR_VELOCITY_KM_S,
    SOLAR_VELOCITY_GAL_LAT_RAD,
    SOLAR_VELOCITY_GAL_LON_RAD,
    EARTH_L2_DISTANCE_KM,
    NUM_THREADS_ENVVAR,
)
from .utilities import (
    NUM_THREADS,
    NUMBA_NUM_THREADS,
    resolve_nthreads,
    resolve_numba_nthreads,
)
from .coordinates import (
    DEFAULT_COORDINATE_SYSTEM,
    DEFAULT_TIME_SCALE,
    ECL_TO_GAL_ROT_MATRIX,
    GAL_TO_ECL_ROT_MATRIX,
    ECL_TO_GAL_EULER,
    GAL_TO_ECL_EULER,
    CoordinateSystem,
    coord_sys_to_healpix_string,
    rotate_coordinates_e2g,
)
from .detectors import (
    DetectorInfo,
    FreqChannelInfo,
    InstrumentInfo,
    detector_list_from_parameters,
)
from .dipole import (
    add_dipole,
    add_dipole_to_observations,
    BeamSParams,
    HWPBeamSParams,
    DipoleType,
)
from .distribute import distribute_evenly, distribute_optimally
from .flags import (
    FLAG_DTYPE,
    FLAG_PLANET,
    FLAG_TIME_CONSTANT,
    flag_planet,
    flag_planets_in_observations,
    get_global_flags,
    get_local_flags,
)
from .planets import (
    PLANETS,
    PLANET_RADII_KM,
    PLANET_TEMPERATURES_K,
    add_planets_to_observations,
    planet_brightness_k_cmb,
    planet_temperature_k,
)
from .gaindrifts import (
    GainDriftType,
    SamplingDist,
    GainDriftParams,
    apply_gaindrift_for_one_detector,
    apply_gaindrift_to_tod,
    apply_gaindrift_to_observations,
)
from .grasp2alm import (
    BeamCut,
    BeamGrid,
    BeamHealpixMap,
    BeamStokesPolar,
    ticra_cut_to_alm,
    ticra_grid_to_alm,
)
from .healpix import (
    UNSEEN_PIXEL_VALUE,
    map_type,
    get_pixel_format,
    write_healpix_map_to_hdu,
    write_healpix_map_to_file,
)
from .hwp import (
    HWP,
    IdealHWP,
    read_hwp_from_hdf5,
)
from .hwp_harmonics.hwp_harmonics import (
    fill_tod_with_hwp_harmonics,
)
from .hwp_jones_parameters import (
    HWPJonesParams,
)
from .hwp_non_ideal import (
    HWPFormalism,
    NonIdealHWP,
)
from .imo import (
    PTEP_IMO_LOCATION,
    Imo,
    FormatSpecification,
    Entity,
    Quantity,
    Release,
)
from .input_sky import SkyGenerator, SkyGenerationParams
from .io import (
    write_list_of_observations,
    read_list_of_observations,
)
from .madam import save_simulation_for_madam
from .maps_and_harmonics import (
    SphericalHarmonics,
    HealpixMap,
    SpinMap,
    interpolate_alm,
    pixelize_alm,
    estimate_alm,
    rotate_alm,
    synthesize_alm,
    compute_cl,
    pixel_window,
    read_cls_from_fits,
    lin_comb_cls,
)
from .mpi import MPI_COMM_WORLD, MPI_ENABLED, MPI_CONFIGURATION
from .mueller_convolver import MuellerConvolver
from .noise import (
    add_white_noise,
    add_one_over_f_noise,
    add_noise,
    add_correlated_noise,
    add_noise_to_observations,
)
from .non_linearity import (
    NonLinParams,
    apply_quadratic_nonlin_for_one_detector,
    apply_quadratic_nonlin_to_observations,
)
from .time_constant import (
    convolve_time_constant,
    deconvolve_time_constant,
    convolve_time_constant_in_observations,
    deconvolve_time_constant_in_observations,
)
from .observations import Observation, TodDescription
from .observation_utilities import (
    normalize_observations,
    for_each_observation,
    for_each_observation_with_pointings,
    prepare_pointings,
    precompute_pointings,
    apply_hwp_to_obs,
)
from .pointing_sys import (
    get_detector_orientation,
    FocalplaneCoord,
    SpacecraftCoord,
    PointingSys,
)
from .pointings import (
    PointingProvider,
)
from .profiler import TimeProfiler, profile_list_to_speedscope
from .quaternions import (
    quat_rotation_x,
    quat_rotation_y,
    quat_rotation_z,
    quat_right_multiply,
    quat_left_multiply,
    rotate_vector,
    rotate_x_vector,
    rotate_y_vector,
    rotate_z_vector,
    all_rotate_vectors,
    all_rotate_x_vectors,
    all_rotate_y_vectors,
    all_rotate_z_vectors,
    multiply_quaternions_list_x_list,
    multiply_quaternions_list_x_one,
    multiply_quaternions_one_x_list,
    normalize_quaternions,
    quat_rotation,
    quat_rotation_brdcast,
    quat_rotation_x_brdcast,
    quat_rotation_y_brdcast,
    quat_rotation_z_brdcast,
)
from .scan_map import (
    scan_map,
    scan_map_in_observations,
    scan_spin_maps,
    scan_spin_maps_in_observations,
)
from .scanning import (
    compute_pointing_and_orientation,
    all_compute_pointing_and_orientation,
    spin_to_ecliptic,
    all_spin_to_ecliptic,
    calculate_sun_earth_angles_rad,
    interpolate_sun_earth_angles_rad,
    RotQuaternion,
    ScanningStrategy,
    SpinningScanningStrategy,
    get_det2ecl_quaternions,
    get_ecl2det_quaternions,
)
from .seeding import (
    get_derived_random_generators,
    get_detector_level_generators_from_hierarchy,
    get_generator_from_hierarchy,
    regenerate_or_check_detector_generators,
    RNGHierarchy,
)
from .simulations import (
    NUMBA_NUM_THREADS_ENVVAR,
    Simulation,
    MpiObservationDescr,
    MpiProcessDescr,
    MpiDistributionDescr,
)
from .spacecraft import (
    compute_l2_pos_and_vel,
    compute_lissajous_pos_and_vel,
    spacecraft_pos_and_vel,
    SpacecraftOrbit,
    SpacecraftPositionAndVelocity,
)
from .units import (
    Units,
    UnitUtils,  # Added helper class
)
from .version import __author__, __version__

# Privilege TBB over OpenPM and the internal Numba implementation of a
# work queue
numba.config.THREADING_LAYER_CONFIG = ["tbb", "omp", "workqueue"]  # type: ignore


__all__ = [
    "__author__",
    "__version__",
    "PTEP_IMO_LOCATION",
    # beam_convolution.py
    "add_convolved_sky_to_one_detector",
    "add_convolved_sky",
    "add_convolved_sky_to_observations",
    "BeamConvolutionParameters",
    # beam_synthesis.py
    "gauss_beam_to_alm",
    "generate_gauss_beam_alms",
    "gauss_bl",
    # constants.py
    "ARCMIN_TO_RAD",
    "C_LIGHT_KM_OVER_S",
    "H_OVER_K_B",
    "T_CMB_K",
    "SOLAR_VELOCITY_KM_S",
    "SOLAR_VELOCITY_GAL_LAT_RAD",
    "SOLAR_VELOCITY_GAL_LON_RAD",
    "EARTH_L2_DISTANCE_KM",
    "NUM_THREADS_ENVVAR",
    # utilities.py
    "NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "resolve_nthreads",
    "resolve_numba_nthreads",
    # units.py
    "Units",
    "UnitUtils",
    # compress.py
    "rle_compress",
    "rle_decompress",
    # bandpasses.py
    "BandPassInfo",
    # healpix.py
    "UNSEEN_PIXEL_VALUE",
    "is_npix_ok",
    "map_type",
    "get_pixel_format",
    "write_healpix_map_to_hdu",
    "write_healpix_map_to_file",
    # distribute.py
    "distribute_evenly",
    "distribute_optimally",
    # imo.py
    "Imo",
    # imoobjects
    "FormatSpecification",
    "Entity",
    "Quantity",
    "Release",
    # detectors.py
    "DetectorInfo",
    "FreqChannelInfo",
    "InstrumentInfo",
    "detector_list_from_parameters",
    # grasp2alm.py
    "BeamCut",
    "BeamGrid",
    "BeamHealpixMap",
    "BeamStokesPolar",
    "ticra_cut_to_alm",
    "ticra_grid_to_alm",
    # hwp.py
    "HWP",
    "IdealHWP",
    "NonIdealHWP",
    "read_hwp_from_hdf5",
    "HWPFormalism",
    # hwp_harmonics.py
    "HWPJonesParams",
    "fill_tod_with_hwp_harmonics",
    # madam.py
    "save_simulation_for_madam",
    # input_sky.py
    "SkyGenerator",
    "SkyGenerationParams",
    # mbs.py
    "FG_MODELS",
    "Mbs",
    "MbsParameters",
    "MbsSavedMapInfo",
    # mpi.py
    "MPI_COMM_WORLD",
    "MPI_ENABLED",
    "MPI_CONFIGURATION",
    # mueller_convolver.py
    "MuellerConvolver",
    # observations.py
    "Observation",
    "TodDescription",
    # profiler.py
    "TimeProfiler",
    "profile_list_to_speedscope",
    # quaternions.py
    "quat_rotation_x",
    "quat_rotation_y",
    "quat_rotation_z",
    "quat_right_multiply",
    "quat_left_multiply",
    "rotate_vector",
    "rotate_x_vector",
    "rotate_y_vector",
    "rotate_z_vector",
    "all_rotate_vectors",
    "all_rotate_x_vectors",
    "all_rotate_y_vectors",
    "all_rotate_z_vectors",
    "multiply_quaternions_list_x_list",
    "multiply_quaternions_list_x_one",
    "multiply_quaternions_one_x_list",
    "normalize_quaternions",
    "quat_rotation",
    "quat_rotation_brdcast",
    "quat_rotation_x_brdcast",
    "quat_rotation_y_brdcast",
    "quat_rotation_z_brdcast",
    # scanning.py
    "compute_pointing_and_orientation",
    "all_compute_pointing_and_orientation",
    "spin_to_ecliptic",
    "all_spin_to_ecliptic",
    "calculate_sun_earth_angles_rad",
    "interpolate_sun_earth_angles_rad",
    "RotQuaternion",
    "ScanningStrategy",
    "SpinningScanningStrategy",
    "get_det2ecl_quaternions",
    "get_ecl2det_quaternions",
    # seeding.py
    "get_derived_random_generators",
    "get_detector_level_generators_from_hierarchy",
    "get_generator_from_hierarchy",
    "regenerate_or_check_detector_generators",
    "RNGHierarchy",
    # pointings.py
    "PointingProvider",
    # observation_utilities.py
    "normalize_observations",
    "for_each_observation",
    "for_each_observation_with_pointings",
    "prepare_pointings",
    "precompute_pointings",
    "apply_hwp_to_obs",
    # mapmaking
    "make_binned_map",
    "make_brahmap_gls_map",
    "make_sanepic_gls_map",
    "estimate_sanepic_noise",
    "compute_sanepic_beam_templates",
    "check_valid_splits",
    "BinnerResult",
    "make_destriped_map",
    "DestriperParameters",
    "DestriperResult",
    "ExternalDestriperParameters",
    "make_h_maps",
    "HMapsResult",
    "load_h_maps_from_file",
    "make_pair_differenced_map",
    "PairDifferencingResult",
    # simulations.py
    "NUMBA_NUM_THREADS_ENVVAR",
    "Simulation",
    "MpiObservationDescr",
    "MpiProcessDescr",
    "MpiDistributionDescr",
    # noise.py
    "add_white_noise",
    "add_one_over_f_noise",
    "add_noise",
    "add_correlated_noise",
    "add_noise_to_observations",
    # scan_map.py
    "scan_map",
    "scan_map_in_observations",
    "scan_spin_maps",
    "scan_spin_maps_in_observations",
    # dipole.py
    "add_dipole",
    "add_dipole_to_observations",
    "BeamSParams",
    "HWPBeamSParams",
    "DipoleType",
    # coordinates.py
    "DEFAULT_COORDINATE_SYSTEM",
    "DEFAULT_TIME_SCALE",
    "ECL_TO_GAL_ROT_MATRIX",
    "GAL_TO_ECL_ROT_MATRIX",
    "ECL_TO_GAL_EULER",
    "GAL_TO_ECL_EULER",
    "CoordinateSystem",
    "coord_sys_to_healpix_string",
    "rotate_coordinates_e2g",
    # spacecraft.py
    "compute_l2_pos_and_vel",
    "compute_lissajous_pos_and_vel",
    "spacecraft_pos_and_vel",
    "SpacecraftOrbit",
    "SpacecraftPositionAndVelocity",
    # io
    "write_list_of_observations",
    "write_observations",
    "read_list_of_observations",
    # flags.py
    "FLAG_DTYPE",
    "FLAG_PLANET",
    "FLAG_TIME_CONSTANT",
    "flag_planet",
    "flag_planets_in_observations",
    "get_local_flags",
    "get_global_flags",
    # planets.py
    "PLANETS",
    "PLANET_RADII_KM",
    "PLANET_TEMPERATURES_K",
    "add_planets_to_observations",
    "planet_brightness_k_cmb",
    "planet_temperature_k",
    # gaindrifts.py
    "GainDriftType",
    "SamplingDist",
    "GainDriftParams",
    "apply_gaindrift_for_one_detector",
    "apply_gaindrift_to_tod",
    "apply_gaindrift_to_observations",
    # non_linearity.py
    "NonLinParams",
    "apply_quadratic_nonlin_for_one_detector",
    "apply_quadratic_nonlin_to_observations",
    # time_constant.py
    "convolve_time_constant",
    "deconvolve_time_constant",
    "convolve_time_constant_in_observations",
    "deconvolve_time_constant_in_observations",
    # pointing_sys.py
    "get_detector_orientation",
    "left_multiply_offset2det",
    "left_multiply_disturb2det",
    "left_multiply_offset2quat",
    "left_multiply_disturb2quat",
    "FocalplaneCoord",
    "SpacecraftCoord",
    "PointingSys",
    # maps_and_harmonics.py
    "SphericalHarmonics",
    "HealpixMap",
    "SpinMap",
    "interpolate_alm",
    "pixelize_alm",
    "estimate_alm",
    "rotate_alm",
    "synthesize_alm",
    "compute_cl",
    "pixel_window",
    "read_cls_from_fits",
    "lin_comb_cls",
]
