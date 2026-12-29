import functools
import importlib.resources
import json
import logging
from collections import Counter
import os
import subprocess
import warnings
from collections import namedtuple
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from shutil import SameFileError, copyfile, copytree
from typing import TYPE_CHECKING, Any, Optional, Union
from uuid import uuid4

if TYPE_CHECKING:
    import brahmap
    import pysanepic

import astropy.time
import astropy.units
import jinja2
import markdown
import matplotlib.pylab as plt
import numba
import numpy as np
import tomlkit
import tomlkit.items
from markdown_katex import KatexExtension

from litebird_sim import constants

from .beam_convolution import (
    BeamConvolutionParameters,
    add_convolved_sky_to_observations,
)
from .beam_synthesis import generate_gauss_beam_alms
from .constants import NUMBA_NUM_THREADS_ENVVAR  # noqa: F401  (re-exported)
from .coordinates import CoordinateSystem, coord_sys_to_healpix_string
from .detectors import UUID, DetectorInfo, FreqChannelInfo, InstrumentInfo
from .dipole import DipoleType, add_dipole_to_observations
from .flags import FLAG_PLANET, FLAG_TIME_CONSTANT, flag_planets_in_observations
from .planets import PLANETS, add_planets_to_observations
from .distribute import distribute_evenly, distribute_optimally
from .gaindrifts import GainDriftParams, GainDriftType, apply_gaindrift_to_observations
from .healpix import write_healpix_map_to_file
from .hwp import HWP
from .hwp_diff_emiss import add_2f_to_observations
from .imo.imo import Imo
from .input_sky import SkyGenerationParams, SkyGenerator, SkyInput
from .io import read_list_of_observations, write_list_of_observations
from .mapmaking import (
    BinnerResult,
    DestriperParameters,
    DestriperResult,
    HMapsResult,
    PairDifferencingResult,
    check_valid_splits,
    destriper_log_callback,
    make_binned_map,
    make_brahmap_gls_map,
    make_sanepic_gls_map,
    estimate_sanepic_noise,
    compute_sanepic_beam_templates,
    make_destriped_map,
    make_h_maps,
    make_pair_differenced_map,
    save_destriper_results,
)
from .maps_and_harmonics import HealpixMap, SphericalHarmonics, SpinMap
from .mpi import MPI_COMM_WORLD, MPI_ENABLED
from .noise import add_noise_to_observations
from .non_linearity import NonLinParams, apply_quadratic_nonlin_to_observations
from .observations import Observation, TodDescription
from .observation_utilities import (
    precompute_pointings,
    prepare_pointings,
)
from .profiler import TimeProfiler, profile_list_to_speedscope
from .scan_map import scan_map_in_observations, scan_spin_maps_in_observations
from .scanning import (
    RotQuaternion,
    ScanningStrategy,
    SharedRotQuaternion,
    SpinningScanningStrategy,
)
from .shared_memory import SharedMemoryManager
from .seeding import RNGHierarchy
from .spacecraft import (
    SpacecraftOrbit,
    SpacecraftPositionAndVelocity,
    spacecraft_pos_and_vel,
)
from .time_constant import (
    convolve_time_constant_in_observations,
    deconvolve_time_constant_in_observations,
)
from .units import Units
from .utilities import resolve_numba_nthreads
from .version import (
    __author__ as litebird_sim_author,
)
from .version import (
    __version__ as litebird_sim_version,
)

log = logging.getLogger(__name__)

DEFAULT_BASE_IMO_URL = "https://litebirdimo.ssdc.asi.it"


OutputFileRecord = namedtuple("OutputFileRecord", ["path", "description"])


def _tomlkit_to_popo(d):
    from datetime import date, datetime, time

    # This is a fix to issue
    # https://github.com/sdispater/tomlkit/issues/43. It converts an
    # object returned by tomlkit into a list of Plain Old Python
    # Objects (POPOs).
    try:
        # Tomlkit's dictionaries, booleans, dates have a "value" field
        # that returns a POPO
        result = getattr(d, "value")
    except AttributeError:
        result = d

    if isinstance(result, list):
        result = [_tomlkit_to_popo(x) for x in result]
    elif isinstance(result, dict):
        result = {
            _tomlkit_to_popo(key): _tomlkit_to_popo(val) for key, val in result.items()
        }
    elif isinstance(result, tomlkit.items.DateTime):
        result = datetime(
            result.year,
            result.month,
            result.day,
            result.hour,
            result.minute,
            result.second,
            tzinfo=result.tzinfo,
        )
    elif isinstance(result, tomlkit.items.Date):
        result = date(result.year, result.month, result.day)
    elif isinstance(result, tomlkit.items.Time):
        result = time(result.hour, result.minute, result.second)
    elif isinstance(result, tomlkit.items.Integer):
        result = int(result)
    elif isinstance(result, tomlkit.items.Float):
        result = float(result)
    elif isinstance(result, tomlkit.items.String):
        result = str(result)
    elif isinstance(result, tomlkit.items.Bool):
        result = bool(result)

    return result


def get_template_file_path(filename: str) -> Path:
    """Return a Path object pointing to the full path of a template file.

    Template files are used by the framework to produce automatic
    reports. They are produced using template files, which usually
    reside in the ``templates`` subfolder of the main repository.

    Given a filename (e.g., ``report_header.md``), this function
    returns a full, absolute path to the file within the ``templates``
    folder of the ``litebird_sim`` source code.
    """
    return Path(
        str(importlib.resources.files("litebird_sim.templates").joinpath(filename))
    )


@dataclass
class MpiObservationDescr:
    """
    This class is used within :class:`.MpiProcessDescr`. It describes the
    kind and size of the data held by a :class:`.Observation` object.

    Its fields are:

    - `det_names` (list of ``str``): names of the detectors handled by
      this observation
    - `tod_names` (list of ``str``): names of the fields containing the TODs
      (e.g., ``tod``, ``cmb_tod``, ``dipole_tod``, …)
    - `tod_shape` (tuples of ``int``): shape of each TOD held by the observation.
      This is *not* a list, because all the TODs are assumed to have the same shape
    - `tod_dtype` (list of ``str``): string representing the NumPy data type of each
      TODs, in the same order as in the field `tod_name`
    - `tod_description` (list of ``str``): list of human-readable descriptions
      for each TOD, in the same order as in the field `tod_name`
    - `start_time` (either a ``float`` or a ``astropy.time.Time``): start date
      of the observation
    - `duration_s` (``float``): duration of the TOD in seconds
    - `num_of_samples` (``int``): number of samples held by this TOD
    - `num_of_detectors` (``int``): number of detectors held by this TOD. It's
      the length of the field `det_names` (see above)
    """

    det_names: list[str]
    tod_names: list[str]
    tod_shape: tuple[int, int] | None
    tod_dtype: list[str]
    tod_description: list[str]
    start_time: float | astropy.time.Time
    duration_s: float
    num_of_samples: int
    num_of_detectors: int


@dataclass
class MpiProcessDescr:
    """
    Description of the kind of data held by a MPI process

    This class is used within :class:`MpiDistributionDescr`. Its fields are:

    - `mpi_rank`: rank of the MPI process described by this instance
    - `observations`: list of :class:`.MpiObservationDescr` objects, each
      describing one observation managed by the MPI process with rank
      `mpi_rank`.
    - `numba_num_of_threads` (``int``): number of threads used by Numba
       in the MPI process with rank `mpi_rank`.
    """

    mpi_rank: int
    numba_num_of_threads: int
    observations: list[MpiObservationDescr]


@dataclass
class _ProcessLayout:
    """What one MPI process holds, for :meth:`.Simulation.describe_mpi_layout`."""

    host: str
    threads: int
    omp: str
    n_obs: int
    n_det: list[int]
    durations_s: list[float]
    samples: int
    tod_bytes: int
    blocks: list[tuple[int, int]]
    split_list: bool


@dataclass
class MpiDistributionDescr:
    """A class that describes how observations are distributed among MPI processes

    The fields defined in this dataclass are the following:

    - `num_of_observations` (int): overall number of observations in *all* the
      MPI processes
    - `detectors` (list of :class:`.DetectorInfo` objects): list of *all* the
      detectors used in the observations
    - `mpi_processes`: list of :class:`.MpiProcessDescr` instances, describing
      the kind of data that each MPI process is currently holding

    Use :meth:`.Simulation.describe_mpi_distribution` to get an instance of this
    object."""

    num_of_observations: int
    detectors: list[DetectorInfo]
    mpi_processes: list[MpiProcessDescr]

    def __repr__(self):
        result = ""
        for cur_mpi_proc in self.mpi_processes:
            result += f"""# MPI rank #{cur_mpi_proc.mpi_rank + 1}

- Number of Numba threads: {cur_mpi_proc.numba_num_of_threads}

"""
            for cur_obs_idx, cur_obs in enumerate(cur_mpi_proc.observations):
                assert cur_obs.tod_shape is not None, "tod_shape should not be None"
                result += """## Observation #{obs_idx}
- Start time: {start_time}
- Duration: {duration_s} s
- {num_of_detectors} detector(s) ({det_names})
- TOD(s): {tod_names}
- TOD shape: {tod_shape}
- Type of the TODs: {tod_dtype}

""".format(
                    obs_idx=cur_obs_idx,
                    start_time=cur_obs.start_time,
                    duration_s=cur_obs.duration_s,
                    num_of_detectors=len(cur_obs.det_names),
                    det_names=",".join(cur_obs.det_names),
                    tod_names=", ".join(cur_obs.tod_names),
                    tod_shape="×".join([str(x) for x in cur_obs.tod_shape]),
                    tod_dtype=", ".join([str(x) for x in cur_obs.tod_dtype]),
                )

        return result


def _profile(function):
    """
    Decorator that monitors the time spent while running `function`

    This decorator should be used only with the methods of the class
    :class:`.Simulation`.
    """

    @functools.wraps(function)
    def profile_wrapper(*args, **kwargs):
        self = args[0]

        with TimeProfiler(name=function.__name__) as prof:
            result = function(*args, **kwargs)

        self.record_profile_info(prof)
        return result

    return profile_wrapper


class Simulation:
    """A container object for running simulations

    This is the most important class in the Litebird_sim framework. It
    initializes an output directory that will contain all the products
    of a simulation and will handle the generation of reports and
    writing of output files.

    Be sure to call :py:meth:`Simulation.flush` when the simulation is
    completed. This ensures that all the information are saved to disk
    before the completion of your script.

    You can access the fields `base_path`, `name`, `mpi_comm`, and
    `description` in the `Simulation` object::

        sim = litebird_sim.Simulation(name="My simulation")
        print(f"Running {sim.name}, saving results in {sim.base_path}")

    The member variable `observations` is a list of
    :class:`.Observation` objects, which is initialized by the method
    :meth:`.create_observations`.

    This class keeps track of any output file saved in `base_path`
    through the member variable `self.list_of_outputs`. This is a list
    of objects of type :py:meth:`OutputFileRecord`, which are 2-tuples
    of the form ``(path, description)``, where ``path`` is a
    ``pathlib.Path`` object and ``description`` is a `str` object::

        for curpath, curdescr in sim.list_of_outputs:
            print(f"{curpath}: {curdescr}")

    When pointing information is needed, you can call the method
    :meth:`.Simulation.set_scanning_strategy`, which
    initializes the members `pointing_freq_hz` and
    `spin2ecliptic_quats`; these members are used by functions like
    :func:`.get_pointings`.

    Args:

        random_seed (int or `None`): the seed used for the random number
            generator. The user is required to set this parameter. By setting it to
            `None`, the generation of random numbers will not be reproducible.

        base_path (str or `pathlib.Path`): the folder that will
            contain the output. If this folder does not exist and the
            user has sufficient rights, it will be created.

        name (str): a string identifying the simulation. This will
            be used in the reports.

        mpi_comm: either `None` (do not use MPI) or a MPI communicator
            object, like `mpi4py.MPI.COMM_WORLD`.

        description (str): a (possibly long) description of the
            simulation, to be put in the report saved in `base_path`).

        start_time (float or ``astropy.time.Time``): the start time of
            the simulation. It can be either an arbitrary
            floating-point number (e.g., 0) or an
            ``astropy.time.Time`` instance; in the latter case, this
            triggers a more precise (and slower) computation of
            pointing information.

        duration_s (float): Number of seconds the simulation should
            last.

        imo (:class:`.Imo`): an instance of the :class:`.Imo` class.
            If not provided, the default constructor will be called,
            which means that the IMO to be used will be the default
            one configured using the ``install_imo`` program.

        parameter_file (str or `pathlib.Path`): path to a TOML file
            that contains the parameters for the simulation. This file
            will be copied into `base_path`, and its contents will be
            read into the field `parameters` (a Python dictionary).

        numba_threads (int): number of threads to use when calling
            Numba functions. If no value is passed but the environment
            variable ``OMP_NUM_THREADS`` is set, its value will be used;
            otherwise a number of threads equal to the number of CPU
            cores will be used.

        numba_threading_layer (str): name of the Numba threading layer
            to use. See the Numba User's Manual:
            <https://numba.readthedocs.io/en/stable/user/threading-layer.html>

        profile_time (bool): if ``True`` (the default), record information about
            the time spent while doing some time-consuming tasks.
    """

    def __init__(
        self,
        random_seed="",
        base_path=None,
        name=None,
        mpi_comm=MPI_COMM_WORLD,
        description="",
        start_time=None,
        duration_s=None,
        imo=None,
        parameter_file=None,
        parameters=None,
        numba_threads=None,
        numba_threading_layer=None,
        profile_time: bool = True,
    ):
        self.mpi_comm = mpi_comm

        self._initialize_logging()

        self.base_path: Path = Path(base_path) if base_path else Path()
        self.name = name

        self.observations: list[Observation] = []

        self.start_time: int | float | astropy.time.Time = start_time
        self.duration_s: int | float = duration_s

        self.detectors: list[DetectorInfo] = []
        self.instrument: InstrumentInfo | None = None
        self.hwp: HWP | None = None

        self.spin2ecliptic_quats = None

        # Created on demand by the methods that accept `shared_memory=True`
        self._shared_memory_manager: SharedMemoryManager | None = None
        # Names of the methods that allocated shared memory, to warn when
        # a second call leaves the previous window allocated
        self._shared_memory_callers: set[str] = set()

        self.description = description

        self.random_seed = random_seed

        self.tod_list: list[TodDescription] = []

        if imo:
            self.imo = imo
        else:
            self.imo = Imo()

        # Resolved below, after _init_missing_params() has had a chance to
        # fill this in from a parameter file: explicit argument takes
        # precedence, then the parameter file, then resolve_numba_nthreads()
        # (NUMBA_NUM_THREADS/OMP_NUM_THREADS/hardware default).
        self.numba_threads = numba_threads
        self.numba_threading_layer = numba_threading_layer

        self.profile_time = profile_time
        self.profile_data: list[TimeProfiler] = []

        assert not (parameter_file and parameters), (
            "you cannot use parameter_file and parameters together "
            + "when constructing a litebird_sim.Simulation object"
        )

        if parameter_file:
            self.parameter_file = Path(parameter_file)

            with self.parameter_file.open("rt") as inpf:
                param_file_contents = "".join(inpf.readlines())

            self.parameters = _tomlkit_to_popo(tomlkit.parse(param_file_contents))
        else:
            self.parameter_file = None
            self.parameters = parameters

        self._init_missing_params()

        self.numba_threads = resolve_numba_nthreads(self.numba_threads)
        numba.set_num_threads(self.numba_threads)

        if self.numba_threading_layer:
            numba.config.THREADING_LAYER = self.numba_threading_layer  # type: ignore[attr-defined]

        self._ensure_base_path_exists()

        if self.parameter_file:
            # Copy the parameter file to the output directory only if
            # it is not already there (this might happen if you did
            # not specify `base_path`, as the default for `base_path`
            # is the current working directory)
            dest_param_file = (self.base_path / self.parameter_file.name).resolve()
            try:
                copyfile(
                    src=self.parameter_file.as_posix(), dst=dest_param_file.as_posix()
                )
            except SameFileError:
                pass

        self.list_of_outputs: list[OutputFileRecord] = []

        self.report = ""

        # Add a header to the report
        self._append_template_to_report(
            "report_header.md",
            name=self.name if (self.name and (self.name != "")) else "<Untitled>",
            description=self.description,
            start_time=self.start_time.to_datetime()
            if isinstance(self.start_time, astropy.time.Time)
            else self.start_time,
            duration_s=self.duration_s,
            random_seed=self.random_seed,
        )

        # Add a header to the report
        if MPI_COMM_WORLD.size > 1:
            import mpi4py
            from mpi4py import MPI

            mpi_version = MPI.Get_version()
            warning_mpi_version = None
            if mpi_version[0] < 4:
                warning_mpi_version = True

            self._append_template_to_report(
                "report_mpi.md",
                mpi4py_version=getattr(mpi4py, "__version__"),
                mpi_version=".".join([str(x) for x in mpi_version]),
                mpi_implementation=str(MPI.Get_library_version()).strip(),
                warning_mpi_version=warning_mpi_version,
            )

        # Check that random_seed has been set
        assert self.random_seed != "", (
            "you must set random_seed (int for reproducible results, "
            + "None for non reproducible results)"
        )

        # Initialize self.RNG_hierarchy. The user is free to
        # call self.init_random() again later
        self.init_rng_hierarchy(self.random_seed)

    def _ensure_base_path_exists(self) -> None:
        assert self.base_path is not None
        # Create any parent folder, and don't complain if the folder
        # already exists
        self.base_path.mkdir(parents=True, exist_ok=True)

    def init_rng_hierarchy(self, random_seed):
        """
        Initialize the RNGHierarchy for this Simulation.

        This method initialize the instance of `RNGHierarchy` constructs the first level of RNG hierarchy using the given
        `random_seed`. It creates one generator per MPI rank (first layer)
        and stores the hierarchy in `self.rng_hierarchy`. It also extracts
        and stores the generator for the current MPI rank in `self.random`.

        Parameters
        ----------
        random_seed : int or None
            Base seed for reproducible RNG streams. If `None`, the generators
            will be non-deterministic.

        Notes
        -----
        - This method is called automatically in the constructor using
          the user-provided `random_seed`, but can be invoked again to
          reseed the simulation at any point.
        """
        self.rng_hierarchy = RNGHierarchy(random_seed, self.mpi_comm)
        self.rng_hierarchy.build_mpi_layer(self.mpi_comm.size)

        self.random = self.rng_hierarchy.get_generator(self.mpi_comm.rank)

    def init_detectors_random(self, num_detectors: int):
        """
        Extend the RNGHierarchy to include detector-level generators.

        After the MPI-level layer has been built, this method spawns one
        RNG generator per detector on each MPI rank. The list of
        detector-level generators for the current rank is stored in
        `self.dets_random`.

        Parameters
        ----------
        num_detectors : int
            Number of detectors per MPI rank to generate RNGs for.

        Raises
        ------
        RuntimeError
            If `self.rng_hierarchy` has not been initialized.
        """
        self.rng_hierarchy.build_detector_layer(num_detectors)

        self.dets_random = self.rng_hierarchy.get_detector_level_generators_on_rank(
            self.mpi_comm.rank
        )

    def init_random(self, random_seed, num_detectors: int):
        """
        Convenience method to initialize both MPI and detector RNGs.

        This method combines `init_rng_hierarchy` and `init_detectors_random`,
        setting up a full two-layer RNG structure in one call:
        1. Builds the MPI-level hierarchy from `random_seed`.
        2. Builds the detector-level layer for `num_detectors` per rank.

        After execution, the following attributes are set:
        - `self.random`: RNG for this MPI rank.
        - `self.dets_random`: List of RNGs for each detector on this rank.

        This is useful if the user want to trigger the construction of the complete hierachy after initialization.

        Parameters
        ----------
        random_seed : int or None
            Base seed for reproducible RNG streams. If `None`, RNGs will be
            non-deterministic.
        num_detectors : int
            Number of detectors per MPI rank.

        Raises
        ------
        RuntimeError
            If the MPI communicator (`self.mpi_comm`) is not set before calling.
        """
        self.init_rng_hierarchy(random_seed)
        self.init_detectors_random(num_detectors)

    def _init_missing_params(self):
        """Initialize empty parameters using self.parameters

        This function should only be called in the ``__init__``
        constructor. It initializes a few member variables with the
        values in self.parameters (usually read from a TOML file), if
        these parameters do not already have a sensible value.

        """
        if not self.parameters:
            return

        try:
            sim_params = self.parameters["simulation"]
        except KeyError:
            return

        if self.random_seed == "":
            self.random_seed = sim_params.get("random_seed", "")

        if not self.base_path:
            self.base_path = Path(sim_params.get("base_path", Path()))

        if not self.start_time:
            from datetime import date, datetime

            self.start_time = sim_params.get("start_time", None)
            if (
                isinstance(self.start_time, str)
                or isinstance(self.start_time, date)
                or isinstance(self.start_time, datetime)
            ):
                self.start_time = astropy.time.Time(self.start_time)

        if not self.duration_s:
            self.duration_s = sim_params.get("duration_s", None)

            # Let's check if the user specified the measurement unit
            # for the duration
            if isinstance(self.duration_s, str):
                conversions = [
                    ("years", getattr(astropy.units, "year")),
                    ("year", getattr(astropy.units, "year")),
                    ("days", getattr(astropy.units, "day")),
                    ("day", getattr(astropy.units, "day")),
                    ("hours", getattr(astropy.units, "hour")),
                    ("hour", getattr(astropy.units, "hour")),
                    ("minutes", getattr(astropy.units, "minute")),
                    ("min", getattr(astropy.units, "minute")),
                    ("sec", getattr(astropy.units, "second")),
                    ("s", getattr(astropy.units, "second")),
                ]

                for conv_str, conv_unit in conversions:
                    if self.duration_s.endswith(" " + conv_str):
                        value = float(self.duration_s.replace(conv_str, ""))
                        self.duration_s = (value * conv_unit).to("s").value
                        break

                if isinstance(self.duration_s, str):
                    # It's still a string, so no valid unit was found
                    # in the for loop above: convert it back to a
                    # number
                    self.duration_s = float(self.duration_s)

        if not self.name:
            self.name = sim_params.get("name", None)

        if self.description == "":
            self.description = sim_params.get("description", "")

        if not self.numba_threads:
            self.numba_threads = sim_params.get("numba_threads", None)

        if not self.numba_threading_layer:
            self.numba_threading_layer = sim_params.get("numba_threading_layer", None)

    def _initialize_logging(self):
        if self.mpi_comm:
            mpi_rank = self.mpi_comm.rank
            log_format = "[%(asctime)s %(levelname)s MPI#{:04d}] %(message)s".format(
                mpi_rank
            )
        else:
            mpi_rank = 0
            log_format = "[%(asctime)s %(levelname)s] %(message)s"

        if "LOG_DEBUG" in os.environ:
            log_level = logging.DEBUG
        else:
            log_level = logging.INFO

        if "LOG_ALL_MPI" in os.environ:
            logging.basicConfig(level=log_level, format=log_format)
        else:
            if mpi_rank == 0:
                logging.basicConfig(level=log_level, format=log_format)
            else:
                logging.basicConfig(level=logging.CRITICAL, format=log_format)

    def write_healpix_map(self, filename: Path, pixels, **kwargs) -> Path:
        """Save a Healpix map in the output folder

        Args:

            filename (``str`` or ``pathlib.Path``): Name of the
                file. It must be a relative path, but it can include
                subdirectories.

            pixels: array containing the pixels, or list of arrays if
                you want to save several maps into the same FITS table
                (e.g., I, Q, U components)

        Return:

            A `pathlib.Path` object containing the full path of the
            FITS file that has been saved.

        Example::

          import numpy as np

          sim = Simulation(base_path="/storage/litebird/mysim")
          pixels = np.zeros(12)
          sim.write_healpix_map("zero_map.fits.gz", pixels)

        This method saves an Healpix map into a FITS files that is
        written into the output folder for the simulation.

        """
        filename = self.base_path / Path(filename)
        write_healpix_map_to_file(filename=filename, pixels=pixels, **kwargs)

        self.list_of_outputs.append(
            OutputFileRecord(path=filename, description="Healpix map")
        )

        return filename

    def _append_template_to_report(self, template_name: str, **kwargs):
        """Append to the report the template `template_name`, expanded with
        `kwargs` (see :meth:`.append_to_report`)"""
        with get_template_file_path(template_name).open("rt") as inpf:
            self.append_to_report(inpf.read(), **kwargs)

    def append_to_report(
        self,
        markdown_text: str,
        append_newline=True,
        figures: list[tuple[Any, str]] | None = None,
        **kwargs,
    ):
        """Append text and figures to the simulation report

        Args:

            markdown_text (str): text to be appended to the report.

            append_newline (bool): append newlines to the end of the
                text. This ensures that calling again this method will
                produce a separate paragraph.

            figures (list of 2-tuples): list of Matplotlib figures to
                be saved in the report. Each tuple must contain one
                figure and one filename. The figures will be saved
                using the specified file name in the output
                directory. The file name must match the one used as
                reference in the Markdown text.

            kwargs: any other keyword argument will be used to expand
                the text `markdown_text` using the `Jinja2 library
                <https://palletsprojects.com/p/jinja/>`_ library.

        A Simulation class can generate reports in Markdown format.
        Use this function to add some text to the report, possibly
        including figures. The function has no effect if called from
        an MPI rank different from #0.

        It is possible to use objects other than Matplotlib
        figures. The only method this function calls is `savefig`,
        with no arguments.

        Images are saved immediately during the call, but the text
        will be written to disk only when
        :py:meth:`~litebird_sim.simulation.Simulation.flush` is called.

        You can put LaTeX formulae in the text, using ``$`...`$``
        for inline equations and the `math` tag in fenced text for
        displayed equations.

        """

        # Generate the report only if running on MPI rank #0
        if self.mpi_comm.rank != 0:
            return

        template = jinja2.Template(markdown_text)
        expanded_text = template.render(**kwargs)
        self.report += expanded_text

        if append_newline:
            self.report += "\n\n"

        for curfig, curfilename in figures or []:
            curpath = self.base_path / curfilename
            curfig.savefig(curpath)
            self.list_of_outputs.append(
                OutputFileRecord(path=curpath, description="Figure")
            )

    def _fill_dictionary_with_imo_information(
        self, dictionary: dict[str, Any], base_imo_url: str
    ):
        # Fill the variable "dictionary" with information about the
        # objects retrieved from the IMO. This is used when producing
        # the final report for a simulation
        if not self.imo:
            return

        entities = [
            self.imo.query_entity(x, track=False)
            for x in self.imo.get_queried_entities()
        ]
        quantities = [
            self.imo.query_quantity(x, track=False)
            for x in self.imo.get_queried_quantities()
        ]
        data_files = [
            self.imo.query_data_file(x, track=False)
            for x in self.imo.get_queried_data_files()
        ]
        warnings = []

        # Check if there are newer versions of the data files used in the simulation
        for cur_data_file in data_files:
            other_data_files = self.imo.get_list_of_data_files(
                getattr(cur_data_file, "quantity"), track=False
            )
            if not other_data_files:
                continue

            if other_data_files[-1] != getattr(cur_data_file, "uuid"):
                warnings.append((cur_data_file, other_data_files[-1]))

        if (not entities) and (not quantities) and (not data_files):
            return

        dictionary["entities"] = entities
        dictionary["quantities"] = quantities
        dictionary["data_files"] = data_files
        dictionary["warnings"] = warnings
        dictionary["base_imo_url"] = base_imo_url

    def _fill_dictionary_with_code_status(self, dictionary, include_git_diff):
        # Fill the variable "dictionary" with information about the
        # status of the "litebird_sim" code (which version is it? was
        # it patched? etc.) It is used when producing the final report
        # for a simulation
        dictionary["litebird_sim_version"] = litebird_sim_version
        dictionary["litebird_sim_author"] = litebird_sim_author

        # Retrieve information about the last git commit
        try:
            proc = subprocess.run(
                ["git", "log", "-1", "--format=format:%h%n%H%n%s%n%an"],
                capture_output=True,
                encoding="utf-8",
            )

            (
                short_commit_hash,
                commit_hash,
                commit_message,
                author,
            ) = proc.stdout.strip().split("\n")

            dictionary["short_commit_hash"] = short_commit_hash
            dictionary["commit_hash"] = commit_hash
            dictionary["author"] = author
            dictionary["commit_message"] = commit_message

            # Retrieve information about changes in the code since the last commit
            if include_git_diff:
                proc = subprocess.run(
                    ["git", "diff", "--no-color", "--exit-code"],
                    capture_output=True,
                    encoding="utf-8",
                )

                if proc.returncode != 0:
                    dictionary["code_diff"] = proc.stdout.strip()

            else:
                dictionary["skip_code_diff"] = True

        except FileNotFoundError:
            # Git is not installed, so ignore the error and continue
            pass
        except Exception as e:
            log.warning(
                f"unable to save information about latest git commit in the report: {e}"
            )

    def record_profile_info(self, profiler: TimeProfiler):
        if self.profile_time:
            self.profile_data.append(profiler)

    def _generate_profile_file(self, file_name: str):
        if not self.profile_time:
            return

        self._ensure_base_path_exists()

        output_file_path = self.base_path / file_name
        with output_file_path.open("wt") as out_file:
            json.dump(profile_list_to_speedscope(self.profile_data), out_file)
        log.info('Profile data saved to file "%s"', str(output_file_path.absolute()))

    def _generate_html_report(self):
        # Expand the markdown text using Jinja2
        with open(self.base_path / "report.md", "w", encoding="utf-8") as outf:
            outf.write(self.report)

        # Now generate an HTML file from Markdown.

        # Please keep these in alphabetic order, so we can detect duplicates!
        md_extensions = [
            KatexExtension(),
            "fenced_code",
            "sane_lists",
            "smarty",
            "tables",
            "toc",
        ]
        html = markdown.markdown(self.report, extensions=md_extensions)

        static_path = importlib.resources.files("litebird_sim.static")
        with (static_path / "report_template.html").open() as inpf:
            html_full_report = jinja2.Template(inpf.read()).render(
                name=self.name, html=html
            )

        # Copy all the files in static/
        static_files_to_copy = ["sakura.css"]
        for curitem in static_files_to_copy:
            source = static_path / curitem
            with importlib.resources.as_file(source) as source_path:
                if source_path.is_dir():
                    copytree(src=source_path, dst=self.base_path)
                else:
                    copyfile(src=source_path, dst=self.base_path / curitem)

        # Finally, write down the full HTML report
        html_report_path = self.base_path / "report.html"
        with open(html_report_path, "w", encoding="utf-8") as outf:
            outf.write(html_full_report)

        return html_report_path

    def flush(
        self,
        include_git_diff=True,
        base_imo_url: str = DEFAULT_BASE_IMO_URL,
        profile_file_name: str | None = None,
    ) -> Path | None:
        """Terminate a simulation.

        This function must be called when a simulation is complete. It
        will save pending data to the output directory.

        It returns a `Path` object pointing to the HTML file that has
        been saved in the directory pointed by ``self.base_path``, or ``None``
        if this is not the MPI root process.

        """

        if not profile_file_name:
            profile_file_name = f"profile_mpi{self.mpi_comm.rank:05d}.json"
        self._generate_profile_file(file_name=profile_file_name)

        dictionary = {"datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        self._fill_dictionary_with_imo_information(
            dictionary, base_imo_url=base_imo_url
        )
        self._fill_dictionary_with_code_status(dictionary, include_git_diff)

        self._append_template_to_report("report_appendix.md", figures=[], **dictionary)

        return self._generate_html_report() if self.mpi_comm.rank == 0 else None

    @_profile
    def set_detectors(
        self,
        channels: FreqChannelInfo | list[FreqChannelInfo] | str | list[str],
        detectors: int | list[int] | str | list[str] = "all",
    ) -> list[DetectorInfo]:
        """
        Fetch detector information from the IMO or FreqChannelInfo objects.

        Args:
            channels: URL, list of URLs, FreqChannelInfo object, or list of
                FreqChannelInfo objects.
            detectors: Selection filter. "all", an integer N (takes first N),
                a list of indices, or a list of detector names.

        Returns:
            list[DetectorInfo]: A list of loaded DetectorInfo objects.
        """

        def slice_detectors(
            detector_names: list[str],
            detector_objs: list[UUID],
            detectors_filter: int | list[int] | str | list[str],
        ) -> tuple[list[str], list[UUID]]:
            num_available = len(detector_names)

            if detectors_filter == "all":
                return detector_names, detector_objs

            if isinstance(detectors_filter, int):
                return (
                    detector_names[:detectors_filter],
                    detector_objs[:detectors_filter],
                )

            filter_list = (
                [detectors_filter]
                if isinstance(detectors_filter, str)
                else detectors_filter
            )

            selected_names = []
            selected_objs = []
            for det in filter_list:
                if isinstance(det, int):
                    if det < num_available:
                        selected_names.append(detector_names[det])
                        selected_objs.append(detector_objs[det])
                elif isinstance(det, str):
                    if det in detector_names:
                        idx = detector_names.index(det)
                        selected_names.append(detector_names[idx])
                        selected_objs.append(detector_objs[idx])

            return selected_names, selected_objs

        # 1. Normalize input into a list
        input_list = channels if isinstance(channels, list) else [channels]

        # 2. Duplicate check (only relevant for URL strings)
        urls_only = [c for c in input_list if isinstance(c, str)]
        if len(urls_only) != len(set(urls_only)):
            log.error(f"Duplicate channel URLs found in input: {urls_only}")
            raise ValueError("channels list contains duplicate strings")

        # 3. Resolve into FreqChannelInfo objects
        channel_infos: list[FreqChannelInfo] = []
        for item in input_list:
            if isinstance(item, str):
                channel_infos.append(FreqChannelInfo.from_imo(self.imo, item))
            elif isinstance(item, FreqChannelInfo):
                channel_infos.append(item)
            else:
                raise TypeError(f"Unsupported type in channels: {type(item)}")

        # 4. Process channels
        full_detectors_list = []
        for channel in channel_infos:
            _, det_urls = slice_detectors(
                channel.detector_names, channel.detector_objs, detectors
            )

            for d_url in det_urls:
                full_detectors_list.append(DetectorInfo.from_imo(self.imo, url=d_url))

        # 5. Final validation logic
        if detectors != "all":
            if isinstance(detectors, int):
                expected_num = len(channel_infos) * detectors
            elif isinstance(detectors, str):
                expected_num = len(channel_infos)
            elif isinstance(detectors, list):
                if all(isinstance(d, int) for d in detectors):
                    expected_num = len(channel_infos) * len(detectors)
                else:
                    # list(str) logic
                    expected_num = len(detectors)
            else:
                expected_num = 0

            actual_num = len(full_detectors_list)

            if actual_num != expected_num:
                log.error(
                    f"Detector mismatch: expected {expected_num} detectors, "
                    f"but found {actual_num} in the provided channels."
                )
                raise ValueError(
                    f"Expected {expected_num} detectors, but got {actual_num}"
                )

        self.detectors = full_detectors_list
        return full_detectors_list

    @_profile
    def create_observations(
        self,
        detectors: None | DetectorInfo | list[DetectorInfo] = None,
        num_of_obs_per_detector: int = 1,
        split_list_over_processes: bool = True,
        det_blocks_attributes: list[str] | None = None,
        n_blocks_det: int = 1,
        n_blocks_time: int = 1,
        root: int = 0,
        tod_dtype: Any | None = None,
        tods: list[TodDescription] | None = None,
        allocate_tod: bool = True,
    ) -> list[Observation]:
        """Create a set of Observation objects.

        This method initializes the `Simulation.observations` field of
        the class with a list of observations referring to the
        detectors listed in `detectors`. By default there is *one*
        observation per detector, but you can tune the number using
        the parameter `num_of_obs_per_detector`: this is useful if you
        are simulating a long experiment in a MPI job.

        If `split_list_over_processes` is set to ``True`` (the
        default), the set of observations will be distributed evenly
        among the MPI processes associated with ``self.mpi_comm``
        (initialized in :meth:`.Simulation.__init__`). If
        `split_list_over_processes` is ``False``, then no distribution
        will happen: this can be useful if you are running a MPI job
        but you want to take care of the actual distribution of the
        observations among the MPI workers instead of relying on the
        default distribution algorithm.

        Each observation can hold information about more than one
        detector; the parameters `n_blocks_det` specify how many
        groups of detectors will be created. For instance, if you are
        simulating 10 detectors and you specify ``n_blocks_det=5``,
        this means that each observation will handle ``10 / 5 = 2``
        detectors. The default is that *all* the detectors be kept
        together (``n_blocks_det=1``). On the other hand, the parameter
        `det_blocks_attributes` specifies the list of detector attributes
        to create the groups of detectors. For example, with
        ``det_blocks_attributes = ["wafer", "pixel"]``, the detectors will
        be divided into groups such that all detectors in a group will
        have the same ``wafer`` and ``pixel`` attribute.

        The parameter `n_blocks_time` specifies the number of time
        splits of the observations. In the case of a 3-month-long
        observation, `n_blocks_time=3` means that each observation
        will cover one month.

        The parameter `tods` specifies how many TOD arrays should be
        created. Each element should be an instance of
        :class:`.TodDescription` and contain the fields:

        - ``name``: the name of the member variable that will be created;
        - ``units``: an item of :class:`Units` describing the physical units
          of the TOD (e.g. ``Units.K_CMB``);
        - ``dtype``: the NumPy type to use, like ``numpy.float32``;
        - - ``description``: a free-form, human-readable description.

        By default, a single TOD named ``"tod"`` is created with
        ``units=Units.K_CMB`` and ``dtype=numpy.float32``, which should be
        adequate for LiteBIRD's purposes. If you want greater accuracy at the
        expense of doubling memory occupation, choose ``numpy.float64``.

        If you specify `tod_dtype`, this will be used as the parameter
        for each TOD specified in `tods`, **overriding only the `dtype` field**
        while preserving each TOD's `name`, `units`, and `description`.
        This keyword is kept for legacy reasons but should be avoided
        in newer code; prefer specifying `dtype` directly in the
        :class:`.TodDescription` instances.

        Parameters
        ----------
        detectors : None | DetectorInfo | list[DetectorInfo], optional
            The detector objects to be assigned to observations. If ``None``
            (default), the method will use the detectors already stored in
            `self.detectors` (e.g., loaded via `set_detectors`). If a single
            `DetectorInfo` or a list is provided, it will use it overriding any
            pre-existing detectors in `self.detectors` and a warning will
            be issued.

        num_of_obs_per_detector : int, optional
            Number of observations to generate per detector. Useful for
            splitting very long simulations into smaller time chunks.

        split_list_over_processes : bool, optional
            If ``True`` (default), observations are evenly assigned across the
            MPI ranks in `self.mpi_comm` (created in :meth:`Simulation.__init__`).
            If ``False``, no automatic distribution happens—useful when you want
            to implement your own custom MPI load balancing.

        det_blocks_attributes : list[str] or None, optional
            Attributes used to group detectors into blocks. For example,
            ``["wafer", "pixel"]`` groups detectors that share the same `wafer`
            *and* `pixel`. If ``None``, detectors are grouped purely by count
            (see `n_blocks_det`).

        n_blocks_det : int, optional
            Number of detector groups per observation. Default: 1.

        n_blocks_time : int, optional
            Number of time chunks per observation. Default: 1.

        root : int, optional
            Rank ID that gathers initial detector lists before redistribution.

        tod_dtype : Any or None, optional
            Overrides the dtype specified in each `TodDescription`. Retained
            only for backwards compatibility; prefer setting the dtype directly
            in `tods`. When set, only the `dtype` field of each TOD is changed;
            `name`, `units`, and `description` are left untouched.

        tods : list[TodDescription], optional
            Descriptions of the TOD arrays to create. The default is a single
            TOD named ``"tod"`` with units ``Units.K_CMB`` and dtype
            ``numpy.float32``.

        allocate_tod : bool, optional
            If ``True`` (default), allocate the TOD arrays immediately when
            constructing each :class:`.Observation`. If ``False``, the
            :class:`.Observation` objects are created without allocating the
            TOD arrays, which can be useful for low-memory workflows or
            when TODs are filled on demand.
        """

        if tods is None:
            tods = [
                TodDescription(
                    name="tod",
                    units=Units.K_CMB,
                    dtype=np.float32,
                    description="Signal",
                )
            ]

        assert self.start_time is not None, (
            "you must set start_time when creating the Simulation object"
        )

        assert isinstance(self.duration_s, (float, int)), (
            "you must set duration_s when creating the Simulation object"
        )

        final_detectors = []

        if detectors is None:
            if hasattr(self, "detectors") and self.detectors:
                final_detectors = self.detectors
            else:
                raise ValueError(
                    "No detectors provided and self.detectors is empty. "
                    "Call set_detectors() or pass a list of detectors."
                )
        else:
            # Check if we are overwriting an existing list
            if hasattr(self, "detectors") and self.detectors:
                # Prepare names for the report
                old_names = ", ".join([d.name for d in self.detectors])

                # Normalize new detectors to a list to extract names
                new_det_list = (
                    [detectors] if isinstance(detectors, DetectorInfo) else detectors
                )
                new_names = ", ".join([d.name for d in new_det_list])

                msg = (
                    "**Warning**: `Simulation.detectors` was already populated but has been "
                    "overwritten by a manual list passed to `create_observations`."
                )
                log.warning(msg)

                # Trigger report entry with name details
                self.append_to_report(
                    markdown_text=(
                        f"### Detector List Override\n\n"
                        f"{msg}\n\n"
                        f"**Original List** ({len(self.detectors)} detectors):\n"
                        f"> {old_names}\n\n"
                        f"**New List** ({len(new_det_list)} detectors):\n"
                        f"> {new_names}\n"
                    ),
                    component="Simulation Hardware",
                )

            if isinstance(detectors, DetectorInfo):
                final_detectors = [detectors]
            else:
                final_detectors = detectors

        self.detectors = final_detectors
        self.init_detectors_random(len(self.detectors))

        observations = []
        duration_s = self.duration_s
        sampfreq_hz = self.detectors[0].sampling_rate_hz
        num_of_samples = int(sampfreq_hz * duration_s)
        samples_per_obs = distribute_evenly(num_of_samples, num_of_obs_per_detector)

        cur_time = self.start_time

        if not tod_dtype:
            self.tod_list = tods
        else:
            self.tod_list = [
                TodDescription(
                    name=x.name,
                    units=x.units,
                    dtype=tod_dtype,
                    description=x.description,
                )
                for x in tods
            ]

        for cur_obs_idx in range(num_of_obs_per_detector):
            nsamples = samples_per_obs[cur_obs_idx].num_of_elements
            cur_obs = Observation(
                detectors=[asdict(d) for d in self.detectors],
                start_time_observation=cur_time,
                start_time_simulation=self.start_time,
                sampling_rate_hz=sampfreq_hz,
                allocate_tod=allocate_tod,
                n_samples_observation=nsamples,
                det_blocks_attributes=det_blocks_attributes,
                n_blocks_det=n_blocks_det,
                n_blocks_time=n_blocks_time,
                comm=(None if split_list_over_processes else self.mpi_comm),
                root=root,
                tods=self.tod_list,
            )
            observations.append(cur_obs)

            time_span = nsamples / sampfreq_hz
            if isinstance(self.start_time, astropy.time.Time):
                time_span = astropy.time.TimeDelta(time_span, format="sec")

            cur_time += time_span

        if split_list_over_processes:
            if self.mpi_comm.size > 1:
                for cur_obs in observations:
                    cur_obs.list_comm = self.mpi_comm
            self.distribute_workload(observations)
        else:
            self.observations = observations

        layout = self.describe_mpi_layout()
        if self.mpi_comm.rank == 0:
            log.info("%s", layout)

        return observations

    def describe_mpi_layout(self) -> str:
        """A compact summary of how the observations are distributed.

        It reports the MPI processes, the nodes and the threads, how each
        observation is cut in blocks, and per process (min and max) the number
        of observations, detectors and samples, the length of the time blocks
        and the memory of the TODs, with warnings for processes without data
        and unbalanced workloads. :meth:`.create_observations` writes it to
        the log; see :meth:`.describe_mpi_distribution` for every observation
        of every process. It must be called by all the MPI processes; the
        text is meaningful on every process.
        """
        import os
        import socket

        obs_list = self.observations or []
        local = _ProcessLayout(
            host=socket.gethostname(),
            threads=numba.get_num_threads(),
            omp=str(os.environ.get("OMP_NUM_THREADS")),
            n_obs=len(obs_list),
            n_det=[int(obs.n_detectors) for obs in obs_list],
            durations_s=[
                obs.n_samples_process / obs.sampling_rate_hz for obs in obs_list
            ],
            samples=sum(
                int(obs.n_samples_process) * int(obs.n_detectors) for obs in obs_list
            ),
            tod_bytes=sum(
                int(getattr(obs, cur_tod.name).nbytes)
                for obs in obs_list
                for cur_tod in self.tod_list
                if getattr(obs, cur_tod.name, None) is not None
            ),
            blocks=sorted(
                {(int(obs.n_blocks_det), int(obs.n_blocks_time)) for obs in obs_list}
            ),
            split_list=any(obs.list_comm is not None for obs in obs_list),
        )
        if self.mpi_comm and MPI_ENABLED and self.mpi_comm.size > 1:
            procs = self.mpi_comm.allgather(local)
        else:
            procs = [local]

        nprocs = len(procs)
        per_node = Counter(p.host for p in procs)
        counts = Counter(per_node.values())
        if len(counts) == 1:
            node_text = f"{next(iter(counts))} per node"
        else:
            node_text = "; ".join(
                f"{n} per node on {k} node{'s' if k > 1 else ''}"
                for n, k in sorted(counts.items(), reverse=True)
            )
        threads = sorted({p.threads for p in procs})
        omp = sorted({str(p.omp) for p in procs})
        split = any(p.split_list for p in procs)
        n_obs_total = (
            sum(p.n_obs for p in procs) if split else max(p.n_obs for p in procs)
        )
        blocks = sorted({b for p in procs for b in p.blocks})

        def minmax(values, fmt="{}"):
            values = list(values)
            if not values:
                return "-", "-"
            return fmt.format(min(values)), fmt.format(max(values))

        def gb(x):
            return f"{x / 1024**3:.1f} GB" if x >= 1024**3 else f"{x / 1024**2:.1f} MB"

        rows = [
            ("observations", minmax(p.n_obs for p in procs)),
            ("detectors per observation", minmax(n for p in procs for n in p.n_det)),
            (
                "time per block [s]",
                minmax((d for p in procs for d in p.durations_s), "{:.0f}"),
            ),
            ("samples (all detectors)", minmax(p.samples for p in procs)),
            (
                "TOD memory",
                (
                    gb(min(p.tod_bytes for p in procs)),
                    gb(max(p.tod_bytes for p in procs)),
                ),
            ),
        ]
        lines = [
            f"MPI layout: {nprocs} process{'es' if nprocs > 1 else ''} on "
            f"{len(per_node)} node{'s' if len(per_node) > 1 else ''} ({node_text}), "
            f"{'/'.join(map(str, threads))} Numba threads per process "
            f"(OMP_NUM_THREADS={'/'.join(omp)})",
            f"Observations: {n_obs_total} in total, "
            + (
                "on one process"
                if nprocs == 1
                else "each observation assigned entirely to one process "
                "(split_list_over_processes=True)"
                if split
                else "each one distributed over all the processes in "
                + ", ".join(f"{d} detector x {t} time blocks" for d, t in blocks)
            ),
            f"{'per process':28s}{'min':>14s}{'max':>14s}",
        ]
        lines += [f"  {name:26s}{lo:>14s}{hi:>14s}" for name, (lo, hi) in rows]
        warnings = []
        empty = sum(p.n_obs == 0 for p in procs)
        if empty:
            warnings.append(f"{empty} process(es) without observations")
        samples = [p.samples for p in procs]
        if max(samples) > 0 and min(samples) < 0.9 * max(samples):
            warnings.append(
                f"unbalanced samples: from {min(samples)} to {max(samples)} per process"
                + (
                    f" (observations per process: {','.join(str(p.n_obs) for p in procs)})"
                    if split
                    else ""
                )
            )
        lines.append("warnings: " + ("; ".join(warnings) if warnings else "none"))
        return "\n".join(lines)

    def get_tod_names(self) -> list[str]:
        return [x.name for x in self.tod_list]

    def get_tod_dtypes(self) -> list[Any]:
        return [x.dtype for x in self.tod_list]

    def get_tod_descriptions(self) -> list[str]:
        return [x.description for x in self.tod_list]

    def get_list_of_tods(self) -> list[TodDescription]:
        return self.tod_list

    def distribute_workload(self, observations: list[Observation]):
        if self.mpi_comm.size == 1:
            self.observations = observations
            return

        cur_rank = self.mpi_comm.rank
        span = distribute_optimally(
            elements=observations,
            num_of_groups=self.mpi_comm.size,
            weight_fn=lambda obs: obs.n_samples_observation,
        )[cur_rank]

        self.observations = observations[
            span.start_idx : (span.start_idx + span.num_of_elements)
        ]

    def describe_mpi_distribution(self) -> MpiDistributionDescr | None:
        """Return a :class:`.MpiDistributionDescr` object describing observations

        This method returns a :class:`.MpiDistributionDescr` that describes the data
        stored in each MPI process running concurrently. It is a great debugging tool
        when you are using MPI, and it can be used for tasks where you have to carefully
        orchestrate they way different MPI processes run together.

        If this method is called before :meth:`.Simulation.create_observations`, it will
        return ``None``.

        This method should be called by *all* the MPI processes. It can be executed in a
        serial environment (i.e., without MPI) and will still return meaningful values.

        The typical usage for this method is to call it once you have called
        :meth:`.Simulation.create_observations` to check that the TODs have been
        laid in memory in the way you expect::

            sim.create_observations(…)
            distr = sim.describe_mpi_distribution()
            if litebird_sim.MPI_COMM_WORLD.rank == 0:
                print(distr)

        """

        if not self.observations:
            return None

        observation_descr: list[MpiObservationDescr] = []
        numba_num_of_threads_all: list[int] = []

        for obs in self.observations:
            cur_det_names = list(obs.name)

            shapes = [
                tuple(getattr(obs, cur_tod.name).shape) for cur_tod in self.tod_list
            ]
            # Check that all the TODs have the same shape
            if shapes:
                for i in range(1, len(shapes)):
                    assert shapes[0] == shapes[i], (
                        f"TOD {self.tod_list[0].name} and {self.tod_list[i].name} "
                        + f"have different shapes: {shapes[0]} vs {shapes[i]}"
                    )

            observation_descr.append(
                MpiObservationDescr(
                    det_names=cur_det_names,
                    tod_names=self.get_tod_names(),
                    tod_shape=shapes[0] if shapes else None,
                    tod_dtype=self.get_tod_dtypes(),
                    tod_description=self.get_tod_descriptions(),
                    start_time=obs.start_time_process,
                    duration_s=obs.n_samples_process / obs.sampling_rate_hz,
                    num_of_samples=obs.n_samples_process,
                    num_of_detectors=obs.n_detectors,
                )
            )

        num_of_observations = len(self.observations)
        numba_num_of_threads = numba.get_num_threads()

        if self.mpi_comm and MPI_ENABLED:
            from mpi4py.MPI import Intracomm

            assert isinstance(MPI_COMM_WORLD, Intracomm)
            observation_descr_all = MPI_COMM_WORLD.allgather(observation_descr)
            num_of_observations_all = MPI_COMM_WORLD.allgather(num_of_observations)
            numba_num_of_threads_all = MPI_COMM_WORLD.allgather(numba_num_of_threads)
        else:
            observation_descr_all = [observation_descr]
            num_of_observations_all = [num_of_observations]
            numba_num_of_threads_all = [numba_num_of_threads]

        mpi_processes: list[MpiProcessDescr] = []
        for i in range(MPI_COMM_WORLD.size):
            mpi_processes.append(
                MpiProcessDescr(
                    mpi_rank=i,
                    observations=observation_descr_all[i],
                    numba_num_of_threads=numba_num_of_threads_all[i],
                )
            )

        return MpiDistributionDescr(
            num_of_observations=sum(num_of_observations_all),
            detectors=self.detectors,
            mpi_processes=mpi_processes,
        )

    @_profile
    def nullify_tod(self, components: str | list[str] = "tod") -> None:
        """
        Set the specified component(s) (default: "tod") of all observations to zero.

        This is typically used to zero out Time-Ordered Data (TOD) in-place across
        all observations.

        Parameters
        ----------
        components : str or list of str, optional
            The attribute name(s) of the data to nullify in each observation.
            Defaults to "tod".

        Raises
        ------
        AttributeError
            If an observation does not have the specified component.
        """
        if isinstance(components, str):
            components = [components]

        for i, cur_obs in enumerate(self.observations):
            for comp in components:
                try:
                    tod = getattr(cur_obs, comp)
                except AttributeError:
                    raise AttributeError(
                        f"Observation {i} does not have attribute '{comp}'"
                    )

                if tod is not None:
                    tod[:, :] = 0

    def set_scanning_strategy(
        self,
        scanning_strategy: None | ScanningStrategy = None,
        imo_url: None | str = None,
        delta_time_s: float = 2.0,
        append_to_report: bool = True,
        shared_memory: bool = False,
    ):
        """Simulate the motion of the spacecraft in free space

        This method computes the quaternions that encode the evolution
        of the spacecraft's orientation in time, assuming the scanning
        strategy described in the parameter `scanning_strategy` (an
        object of a class derived by :class:`.ScanningStrategy`; most
        likely, you want to use :class:`SpinningScanningStrategy`).
        The result is saved in the member variable
        ``spin2ecliptic_quats``, which is an instance of the class
        :class:`.TimeDependentQuaternion`. These quaternions are
        usually sampled at a sampling frequency that is lower than
        the sampling frequency of the scientific data. They are saved
        in the field `spin2ecliptic_quats` of the :class:`.Simulation`
        class.

        You can choose to use the `imo_url` parameter instead of
        `scanning_strategy`: in this case, it will be assumed that you
        want to simulate a nominal, spinning scanning strategy, and
        the object in the IMO with address `imo_url` (e.g.,
        ``/releases/v1.0/satellite/scanning_parameters/``) describing
        the parameters of the scanning strategy will be loaded. In
        this case, a :class:`SpinningScanningStrategy` object will be
        created automatically.

        The parameter `delta_time_s` specifies how often should
        quaternions be computed; see
        :meth:`.ScanningStrategy.set_scanning_strategy` for
        more information. The quaternions are interpolated with slerp,
        whose error grows as ``spin_rate * precession_rate * delta_time_s**2``:
        with the default of 2 s, it is ~1 arcsec at 0.3 rpm. Use a smaller
        value if you need more accuracy or faster spin rates.

        If the parameter `append_to_report` is set to ``True`` (the
        default), some information about the pointings will be included
        in the report saved by the :class:`.Simulation` object. This will
        be done only if the process has rank #0.

        If `shared_memory` is ``True``, the quaternions are computed once per
        computing node and kept in MPI shared memory, which all the MPI
        processes running on that node read. This requires MPI.

        """
        assert not (scanning_strategy and imo_url), (
            "you must either specify scanning_strategy or imo_url (but not"
            "the two together) when calling Simulation.set_scanning_strategy"
        )

        if not scanning_strategy:
            if not imo_url:
                imo_url = "/releases/v1.0/satellite/scanning_parameters/"

            scanning_strategy = SpinningScanningStrategy.from_imo(
                imo=self.imo, url=imo_url
            )

        def generate_quaternions() -> RotQuaternion:
            return scanning_strategy.generate_spin2ecl_quaternions(
                start_time=self.start_time,
                time_span_s=self.duration_s,
                delta_time_s=delta_time_s,
            )

        if shared_memory:
            self.spin2ecliptic_quats = self._share_quaternions_in_node(
                generate_quaternions, caller="set_scanning_strategy"
            )
        else:
            self.spin2ecliptic_quats = generate_quaternions()
        quat_memory_size_bytes = self.spin2ecliptic_quats.nbytes()

        num_of_obs = len(self.observations)
        if append_to_report and MPI_ENABLED:
            num_of_obs = self.mpi_comm.allreduce(num_of_obs)

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_quaternions.md",
                num_of_obs=num_of_obs,
                num_of_mpi_processes=MPI_COMM_WORLD.size,
                delta_time_s=delta_time_s,
                quat_memory_size_bytes=quat_memory_size_bytes,
            )

    def _share_quaternions_in_node(
        self, compute: Callable[[], RotQuaternion], caller: str
    ) -> SharedRotQuaternion:
        """Compute quaternions once per node and share them in MPI shared memory

        Only the root process of each node calls `compute`; the result is
        copied into a MPI shared-memory window, which the other processes
        running on the same node can only read.
        """
        if self._shared_memory_manager is None:
            if not MPI_ENABLED:
                raise RuntimeError(
                    "shared_memory=True requires MPI, but MPI is not enabled "
                    "(mpi4py is not installed or LITEBIRD_SIM_MPI is set to 0)"
                )

            from mpi4py.MPI import Intracomm

            assert isinstance(self.mpi_comm, Intracomm)
            self._shared_memory_manager = SharedMemoryManager(base_comm=self.mpi_comm)

        manager = self._shared_memory_manager
        is_node_root = manager.node_rank == manager.node_root

        if caller in self._shared_memory_callers and is_node_root:
            log.warning(
                "Simulation.%s(shared_memory=True) was already called: the "
                "shared memory allocated by the previous call will not be "
                "freed until the program ends",
                caller,
            )
        self._shared_memory_callers.add(caller)

        quats = compute() if is_node_root else None
        shape, dtype, start_time, sampling_rate_hz = manager.node_comm.bcast(
            (
                quats.quats.shape,
                quats.quats.dtype,
                quats.start_time,
                quats.sampling_rate_hz,
            )
            if quats is not None
            else None,
            root=manager.node_root,
        )

        flat_array, win = manager.alloc_shared_node(
            size=int(np.prod(shape)), dtype=dtype
        )
        shared_quats = flat_array.reshape(shape)

        win.Fence()
        if quats is not None:
            shared_quats[:] = quats.quats
        win.Fence()

        if not is_node_root:
            shared_quats.flags.writeable = False

        return SharedRotQuaternion(
            quats=shared_quats,
            start_time=start_time,
            sampling_rate_hz=sampling_rate_hz,
        )

    def set_instrument(self, instrument: InstrumentInfo):
        """Set the instrument to be used in the simulation.

        This function sets the ``self.instrument`` field to the instance
        of the class :class:`.InstrumentInfo` that has been passed as
        argument. The purpose of the instrument is to provide the reference
        frame for the direction of each detector.

        Note that you should not simulate more than one instrument in the same
        simulation. This is enforced by the fact that if you call `set_instrument`
        twice, the second call will overwrite the instrument that was formerly
        set.
        """
        self.instrument = instrument

    def set_hwp(self, hwp: HWP):
        """Set the HWP to be used in the simulation. This method should be used
        if the hwp is the same for all observations. Otherwise, Observation.set_hwp()
        should be used.

        The argument must be an instance of a class derived from :class:`.HWP`, either
        :class:`.IdealHWP` or :class:`.NonIdealHWP`.
        """

        # TODO add warning that if this method is created before creating
        # observations, then all observations will share the same HWP instance
        # by default.

        self.hwp = hwp

        for obs in self.observations:
            obs.set_hwp(hwp)

    @_profile
    def prepare_pointings(
        self,
        append_to_report: bool = True,
        shared_memory: bool = False,
    ):
        """Trigger the computation of the quaternions needed to compute pointings.

        This method must be called after having set the scanning strategy, the
        instrument, the HWP, and the list of detectors to simulate through calls to
        :meth:`.set_instrument` and :meth:`.add_detector`. A set of observations must
        have been created using the method :meth:`.create_observations`.

        It combines the quaternions of the spacecraft, of the instrument, and of the detectors
        and prepares a number of data structures that will be used by the method
        :meth:`.Observation.get_pointings` to determine the pointing angles and the HWP angle.

        The boresight quaternions are the same for all the observations, which
        share one copy of them. If `shared_memory` is ``True``, this copy is
        computed once per computing node and kept in MPI shared memory, which
        all the MPI processes running on that node read. This requires MPI.
        """
        assert self.observations, (
            "You must call Simulation.create_observations() "
            "before calling Simulation.prepare_pointings"
        )
        assert self.instrument, (
            "You must call Simulation.set_instrument() "
            "before calling Simulation.prepare_pointings"
        )
        assert self.spin2ecliptic_quats, (
            "You must call Simulation.set_scanning_strategy() "
            "before calling Simulation.prepare_pointings"
        )

        if shared_memory:
            instrument = self.instrument
            spin2ecliptic_quats = self.spin2ecliptic_quats
            bore2ecliptic_quats = self._share_quaternions_in_node(
                lambda: spin2ecliptic_quats * instrument.bore2spin_quat,
                caller="prepare_pointings",
            )
            for cur_obs in self.observations:
                cur_obs._set_pointing_provider(
                    bore2ecliptic_quats=bore2ecliptic_quats, hwp=self.hwp
                )
        else:
            prepare_pointings(
                observations=self.observations,
                instrument=self.instrument,
                spin2ecliptic_quats=self.spin2ecliptic_quats,
                hwp=self.hwp,
            )

        pointing_provider = self.observations[0].pointing_provider

        # One copy of the quaternions per MPI process, or per node with shared memory
        memory_occupation = pointing_provider.bore2ecliptic_quats.quats.nbytes
        if shared_memory:
            assert self._shared_memory_manager is not None
            if (
                self._shared_memory_manager.node_rank
                != self._shared_memory_manager.node_root
            ):
                memory_occupation = 0
        num_of_obs = len(self.observations)
        if append_to_report and MPI_ENABLED:
            memory_occupation = self.mpi_comm.allreduce(memory_occupation)
            num_of_obs = self.mpi_comm.allreduce(num_of_obs)

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_pointings.md",
                num_of_obs=num_of_obs,
                hwp_description=str(self.hwp) if self.hwp else "No HWP",
                num_of_mpi_processes=MPI_COMM_WORLD.size,
                memory_occupation=int(memory_occupation),
            )

    def precompute_pointings(self, pointings_dtype=np.float64) -> None:
        """Compute all the pointings for all observations and save them

        Save the pointing matrix of each :class:`.Observation` object in this simulation
        into a field named ``pointing_matrix`` (a matrix with shape ``(N_d, N_samples, 3)``,
        where ``N_d`` is the number of detectors). If a HWP was set, its angle will be
        saved as well in a field named `hwp_angle` (a vector of ``(N_samples,)`` elements).

        This method can take a significant amount of memory, but it might speed up the
        execution if you plan to access the pointings repeatedly during a simulation.
        """
        precompute_pointings(
            observations=self.observations,
            pointings_dtype=pointings_dtype,
        )

    @_profile
    def compute_pos_and_vel(
        self,
        delta_time_s=86400.0,
        solar_velocity_km_s: float = constants.SOLAR_VELOCITY_KM_S,
        solar_velocity_gal_lat_rad: float = constants.SOLAR_VELOCITY_GAL_LAT_RAD,
        solar_velocity_gal_lon_rad: float = constants.SOLAR_VELOCITY_GAL_LON_RAD,
    ):
        """
        Computes the position and the velocity of the spacescraft for computing
        the dipole.
        It wraps the :class:`.SpacecraftOrbit` and calls :meth:`.SpacecraftOrbit`.
        The parameters that can be modified are the sampling of position and velocity
        and the direction and amplitude of the solar dipole.
        Default values for solar dipole from Planck 2018 Solar dipole (see arxiv:
        1807.06207)
        """

        assert isinstance(self.start_time, astropy.time.Time)
        orbit = SpacecraftOrbit(
            self.start_time,
            solar_velocity_km_s=solar_velocity_km_s,
            solar_velocity_gal_lat_rad=solar_velocity_gal_lat_rad,
            solar_velocity_gal_lon_rad=solar_velocity_gal_lon_rad,
        )

        self.pos_and_vel = spacecraft_pos_and_vel(
            orbit=orbit, observations=self.observations, delta_time_s=delta_time_s
        )

    def _prepare_for_planets(self) -> SpacecraftPositionAndVelocity | None:
        # Planets need astropy times and the position of the spacecraft,
        # computed as in add_dipole if missing. MPI processes without
        # observations have no orbit to compute, but must still take part in
        # the reductions of flag_planets
        if not isinstance(self.start_time, astropy.time.Time):
            raise ValueError("Planets need a start_time of type astropy.time.Time")
        if not self.observations:
            return None
        if not hasattr(self, "pos_and_vel"):
            self.compute_pos_and_vel()
        return self.pos_and_vel

    @_profile
    def add_planets(
        self,
        planets: str | list[str] | tuple[str, ...] = PLANETS,
        component: str = "tod",
        bandpass_integration: bool = False,
        append_to_report: bool = True,
    ):
        """Add the signal of the planets to the TODs

        This is a wrapper for :func:`.add_planets_to_observations`; the
        position of the spacecraft is computed with
        :meth:`.compute_pos_and_vel` if needed. It must be called after
        :meth:`.prepare_pointings`.
        """
        pos_and_vel = self._prepare_for_planets()
        planets = [planets] if isinstance(planets, str) else list(planets)
        add_planets_to_observations(
            observations=self.observations,
            pos_and_vel=pos_and_vel,
            planets=planets,
            component=component,
            bandpass_integration=bandpass_integration,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_add_planets.md",
                planets=", ".join(planets),
                component=component,
                bandpass_integration=bandpass_integration,
            )

    @_profile
    def flag_planets(
        self,
        planets: str | list[str] | tuple[str, ...] = PLANETS,
        radius_fwhm: float | dict[str, float] = 3.0,
        threshold_k_cmb: float | None = None,
        bandpass_integration: bool = False,
        bit: int = FLAG_PLANET,
        append_to_report: bool = True,
    ) -> dict[str, int]:
        """Flag the samples close to the planets in ``local_flags``

        This is a wrapper for :func:`.flag_planets_in_observations`; the
        position of the spacecraft is computed with
        :meth:`.compute_pos_and_vel` if needed. It must be called after
        :meth:`.prepare_pointings`. Return the number of flagged samples for
        each planet, summed over all the MPI processes.
        """
        pos_and_vel = self._prepare_for_planets()
        num_of_flagged = flag_planets_in_observations(
            observations=self.observations,
            pos_and_vel=pos_and_vel,
            planets=planets,
            radius_fwhm=radius_fwhm,
            threshold_k_cmb=threshold_k_cmb,
            bandpass_integration=bandpass_integration,
            bit=bit,
        )
        num_of_samples = sum(
            obs.n_detectors * obs.n_samples_process for obs in self.observations
        )
        if MPI_ENABLED:
            num_of_flagged = {
                planet: self.mpi_comm.allreduce(n)
                for planet, n in num_of_flagged.items()
            }
            num_of_samples = self.mpi_comm.allreduce(num_of_samples)

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_flag_planets.md",
                radius_fwhm=radius_fwhm,
                threshold_k_cmb=threshold_k_cmb,
                bit=bit,
                flagged=[
                    (planet, n, 100.0 * n / max(num_of_samples, 1))
                    for planet, n in num_of_flagged.items()
                ],
            )

        return num_of_flagged

    @_profile
    def add_dipole(
        self,
        t_cmb_k: float = constants.T_CMB_K,
        dipole_type: DipoleType = DipoleType.TOTAL_FROM_LIN_T,
        component: str = "tod",
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        apply_convolution: bool = False,
        beam_alms: SphericalHarmonics | dict[str, SphericalHarmonics] | None = None,
    ):
        """
        Fills the tod with dipole.

        This is a wrapper for the function :func:`.add_dipole_to_observations`;
        see it for `apply_convolution` and `beam_alms` (the dipole convolved
        with the beam, by moment expansion).

        This method must be called after having set the scanning strategy, the
        instrument, the list of detectors to simulate through calls to
        :meth:`.set_instrument` and :meth:`.create_observations`, and the pointing
        through :meth:`.prepare_pointings`.
        """

        if not hasattr(self, "pos_and_vel"):
            self.compute_pos_and_vel()

        add_dipole_to_observations(
            observations=self.observations,
            pos_and_vel=self.pos_and_vel,
            t_cmb_k=t_cmb_k,
            dipole_type=dipole_type,
            component=component,
            pointings_dtype=pointings_dtype,
            apply_convolution=apply_convolution,
            beam_alms=beam_alms,
            hwp=self.hwp,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            dip_lat_deg = np.rad2deg(self.pos_and_vel.orbit.solar_velocity_gal_lat_rad)
            dip_lon_deg = np.rad2deg(self.pos_and_vel.orbit.solar_velocity_gal_lon_rad)
            dip_velocity = self.pos_and_vel.orbit.solar_velocity_km_s

            self._append_template_to_report(
                "report_dipole.md",
                t_cmb_k=t_cmb_k,
                dipole_type=dipole_type,
                dip_lat_deg=dip_lat_deg,
                dip_lon_deg=dip_lon_deg,
                dip_velocity=dip_velocity,
            )

    @_profile
    def fill_tods(
        self,
        maps: SkyInput | None = None,
        component: str = "tod",
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        integrate_in_band: bool = False,
        band_filenames: list[str] | None = None,
        nthreads: int | None = None,
    ):
        """Fills the Time-Ordered Data (TOD) by scanning a given sky map.

        This is a wrapper to the function :func:`.scan_map_in_observations`.
        `band_filenames` is deprecated and has no effect.

        This method must be called after having set the scanning
        strategy, the instrument, the list of detectors to simulate
        through calls to :meth:`.set_instrument` and
        :meth:`.create_observations`, and the method
        :meth:`.prepare_pointings`. maps is assumed to be produced by
        :class:`.SkyGenerator` or through :meth:`.get_sky`.

        """

        if band_filenames is not None:
            warnings.warn(
                "Simulation.fill_tods: band_filenames has no effect and is deprecated",
                DeprecationWarning,
                stacklevel=2,
            )

        scan_map_in_observations(
            observations=self.observations,
            maps=maps,
            hwp=self.hwp if self.hwp else None,
            component=component,
            pointings_dtype=pointings_dtype,
            integrate_in_band=integrate_in_band,
            nthreads=nthreads,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            if maps is None:
                assert self.observations, "No observations available"
                maps = self.observations[0].sky
            assert maps is not None
            if isinstance(maps, dict):
                if "SkyGenerationParams" in maps.keys():
                    assert isinstance(maps["SkyGenerationParams"], SkyGenerationParams)
                    if maps["SkyGenerationParams"].make_fg:
                        fg_model = maps["SkyGenerationParams"].fg_models
                    else:
                        fg_model = "N/A"

                    self._append_template_to_report(
                        "report_scan_map.md",
                        nside=maps["SkyGenerationParams"].nside,
                        has_cmb=maps["SkyGenerationParams"].make_cmb,
                        has_fg=maps["SkyGenerationParams"].make_fg,
                        fg_model=fg_model,
                    )
            elif isinstance(maps, HealpixMap):
                nside = HealpixMap.npix_to_nside(maps.npix)
                self._append_template_to_report(
                    "report_scan_map.md",
                    nside=nside,
                    has_cmb="N/A",
                    has_fg="N/A",
                    fg_model="N/A",
                )
            else:
                self._append_template_to_report(
                    "report_scan_map.md",
                    nside="N/A",
                    has_cmb="N/A",
                    has_fg="N/A",
                    fg_model="N/A",
                )

    @_profile
    def scan_spin_maps(
        self,
        spin_maps: SpinMap | dict[str, SpinMap],
        component: str = "tod",
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        nthreads: int | None = None,
    ):
        """Fills the Time-Ordered Data (TOD) by scanning a set of spin maps.

        This is a wrapper to the function
        :func:`.scan_spin_maps_in_observations`.

        """
        if nthreads is None:
            nthreads = self.numba_threads

        scan_spin_maps_in_observations(
            observations=self.observations,
            spin_maps=spin_maps,
            component=component,
            pointings_dtype=pointings_dtype,
            nthreads=nthreads,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            assert self.observations, "No observations available"
            if isinstance(spin_maps, dict):
                assert spin_maps, "spin_maps must not be empty"
                first_maps = next(iter(spin_maps.values()))
            else:
                first_maps = spin_maps

            self._append_template_to_report(
                "report_scan_spin_maps.md",
                spins=", ".join(str(spin) for spin in first_maps.spins),
                nside=first_maps.nside,
                n_detectors=sum(len(obs.name) for obs in self.observations),
            )

    @_profile
    def get_gauss_beam_alms(
        self,
        lmax: int,
        mmax: int | None = None,
        channels: FreqChannelInfo | list[FreqChannelInfo] | None = None,
        store_in_observation: bool = False,
    ) -> dict[str, SphericalHarmonics]:
        """
        Compute Gaussian beam spherical harmonic coefficients.

        This function synthesizes beam `a_lm` coefficients from the information
        stored in the detectors list.

        Parameters:
        -----------
        lmax : int
            Maximum multipole moment.
        mmax : int | None, default=None
            Maximum azimuthal multipole moment. Defaults to `lmax` if None.
        channels : FreqChannelInfo or list of FreqChannelInfo, optional
            Frequency channels to use in the simulation. If None, it uses the detectors
            from the observations.
        store_in_observation : bool, optional
            If True, the computed blms will be stored in the `blms` attribute of
            the observation object.

        Returns
        -------
        dict[str, SphericalHarmonics]
            A dictionary containing beam `a_lm` values per detector.
            The keys are detector names (str) and the values are instances of
            :class:`SphericalHarmonics`.

        Raises
        ------
        ValueError
            If no observations are available to generate sky maps.
        """

        if not self.observations:
            raise ValueError("No observations available to generate sky maps.")

        return generate_gauss_beam_alms(
            self.observations[0],
            lmax,
            mmax,
            channels=channels,
            store_in_observation=store_in_observation,
        )

    @_profile
    def get_sky(
        self,
        parameters: SkyGenerationParams,
        channels: FreqChannelInfo | list[FreqChannelInfo] | None = None,
        detectors: DetectorInfo | list[DetectorInfo] | None = None,
        store_in_observation: bool = False,
    ) -> (
        HealpixMap
        | SphericalHarmonics
        | dict[str, HealpixMap | SphericalHarmonics | SkyGenerationParams]
        | dict[str, dict[str, HealpixMap | SphericalHarmonics]]
    ):
        """
        Generates sky maps for the observations using the provided parameters.
        If `channels` is not provided, it automatically infers the detectors
        used in the current observations and constructs the SkyGenerator instance accordingly.
        otherwise a map per channel provided is returned

        Parameters
        ----------
        parameters : SkyGenerationParams
            Configuration object containing nside, models, units, etc.
        channels : FreqChannelInfo or list of FreqChannelInfo, optional
            Frequency channels to use in the simulation. If None, it uses the detectors
            from the current observations.
        store_in_observation : bool, optional
            If True, the computed sky will be stored in the `sky` attribute of
            the observation object.

        Returns
        -------
        dict[str, HealpixMap | SphericalHarmonics]
            A dictionary containing the simulated sky components.
            The keys are detector or channel names (str), and the values are either:
            - :class:`SphericalHarmonics`: If the simulation is configured in harmonic space.
            - :class:`HealpixMap`: If the simulation is configured in pixel space.

        Raises
        ------
        ValueError
            If no observations are available to generate sky maps.

        """

        if getattr(parameters, "seed_cmb", None) is None:
            log.warning(
                "seed_cmb is None. This could lead to unexpected behavior in MPI jobs."
            )

        if not self.observations:
            raise ValueError("No observations available to generate sky maps.")

        if channels is None and detectors is None:
            # Use detectors from observations
            detector_names = set(self.observations[0].name)
            detector_list = [
                det for det in self.detectors if det.name in detector_names
            ]

            sky_gen = SkyGenerator(
                parameters=parameters, channels=None, detectors=detector_list
            )
        else:
            sky_gen = SkyGenerator(
                parameters=parameters, channels=channels, detectors=detectors
            )

        sky = sky_gen.execute()

        if store_in_observation:
            for obs in self.observations:
                obs.sky = sky

        return sky

    @_profile
    def convolve_sky(
        self,
        sky_alms: None | (SphericalHarmonics | dict[str, SphericalHarmonics]) = None,
        beam_alms: None | (SphericalHarmonics | dict[str, SphericalHarmonics]) = None,
        input_sky_alms_in_galactic: bool | None = None,
        convolution_params: BeamConvolutionParameters | None = None,
        component: str = "tod",
        pointings_dtype=np.float64,
        nside_centering: int | None = None,
        append_to_report: bool = True,
        nthreads: int | None = None,
    ):
        """Fills the TODs, convolving a set of alms.

        This is a wrapper to the function
        :func:`.add_convolved_sky_to_observations`.

        This method must be called after having set the scanning
        strategy, the instrument, the list of detectors to simulate
        through calls to :meth:`.set_instrument` and
        :meth:`.set_detectors`, and the method
        :meth:`.prepare_pointings`. alms are assumed to be produced by
        :class:`.SkyGenerator`. The coordinate system of the alms is taken
        from them: `input_sky_alms_in_galactic` is deprecated and has no
        effect.

        """

        if input_sky_alms_in_galactic is not None:
            warnings.warn(
                "Simulation.convolve_sky: input_sky_alms_in_galactic has no effect "
                "and is deprecated; the coordinates are those of the alms",
                DeprecationWarning,
                stacklevel=2,
            )

        add_convolved_sky_to_observations(
            observations=self.observations,
            sky_alms=sky_alms,
            beam_alms=beam_alms,
            component=component,
            convolution_params=convolution_params,
            pointings_dtype=pointings_dtype,
            nside_centering=nside_centering,
            nthreads=nthreads,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            if sky_alms is None:
                assert self.observations, "No observations available"
                sky_alms = self.observations[0].sky
            if isinstance(sky_alms, dict):
                if "SkyGenerationParams" in sky_alms.keys():
                    assert isinstance(
                        sky_alms["SkyGenerationParams"], SkyGenerationParams
                    )
                    if sky_alms["SkyGenerationParams"].make_fg:
                        fg_model = sky_alms["SkyGenerationParams"].fg_models
                    else:
                        fg_model = "N/A"

                    self._append_template_to_report(
                        "report_convolve_sky.md",
                        has_cmb=sky_alms["SkyGenerationParams"].make_cmb,
                        has_fg=sky_alms["SkyGenerationParams"].make_fg,
                        fg_model=fg_model,
                    )
            else:
                self._append_template_to_report(
                    "report_convolve_sky.md",
                    has_cmb="N/A",
                    has_fg="N/A",
                    fg_model="N/A",
                )

    @_profile
    def add_2f(
        self,
        component: str = "tod",
        amplitude_2f_k: float | None = None,
        append_to_report: bool = False,
        pointings_dtype=np.float64,
    ):
        """Add the HWP differential emission to all the observations of this
        simulation

        This method must be called after having set the scanning strategy, the
        instrument, the list of detectors to simulate through calls to
        :meth:`.set_instrument` and :meth:`.add_detector`, and the pointing
        through :meth:`.prepare_pointings`.
        """

        add_2f_to_observations(
            observations=self.observations,
            hwp=self.hwp,
            component=component,
            amplitude_2f_k=amplitude_2f_k,
            pointings_dtype=pointings_dtype,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            if amplitude_2f_k is None:
                amp = "Amplitudes taken from IMo"
            else:
                amp = amplitude_2f_k

            self._append_template_to_report(
                "report_2f.md",
                amplitude_2f=amp,
            )

    @_profile
    def apply_quadratic_nonlin(
        self,
        nl_params: NonLinParams | None = None,
        user_seed: int | None = None,
        component: str = "tod",
        append_to_report: bool = False,
        conv_K_CMB_to_MJy_over_sr: bool = False,
    ):
        """A method to apply non-linearity to the observation.

        This is a wrapper around
        :func:`.apply_quadratic_nonlin_to_observations()` that
        applies non-linearity to a list of :class:`.Observation` instance. Random number generators are obtained for each detector, independently of the MPI distribution across detectors and time. Setting the `user_seed` argument is required for this.
        conv_K_CMB_to_MJy_over_sr (bool, optional) is a flag for temperature to spectral radiance
        units conversion. Defaults to False.
        """

        assert user_seed is not None, (
            "user_seed must be given in apply_quadratic_nonlin."
        )

        if nl_params is None:
            nl_params = NonLinParams()

        apply_quadratic_nonlin_to_observations(
            observations=self.observations,
            nl_params=nl_params,
            user_seed=user_seed,
            component=component,
            conv_K_CMB_to_MJy_over_sr=conv_K_CMB_to_MJy_over_sr,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            if nl_params is None:
                g = "Detector non-linearity factor taken from IMo"
            else:
                g = nl_params

            self._append_template_to_report(
                "report_quad_nonlin.md",
                g=g,
                conv_K_CMB_to_MJy_over_sr=conv_K_CMB_to_MJy_over_sr,
            )

    @_profile
    def convolve_time_constant(
        self,
        time_constant_ms: float | np.ndarray | None = None,
        component: str = "tod",
        bit: int = FLAG_TIME_CONSTANT,
    ):
        """Convolve the TOD of all the observations with the time constant of the
        detectors

        This is a wrapper around :func:`.convolve_time_constant_in_observations`.
        If `time_constant_ms` is ``None``, the time constants are taken from the
        ``time_constant_ms`` field of :class:`.DetectorInfo`. The order of the calls
        is up to the user: only what is in `component` at the time of the call
        is filtered. The samples close to the edges are flagged with `bit` in
        ``Observation.local_flags`` (``bit=0`` disables it).
        """
        convolve_time_constant_in_observations(
            observations=self.observations,
            time_constant_ms=time_constant_ms,
            component=component,
            bit=bit,
        )

    @_profile
    def deconvolve_time_constant(
        self,
        time_constant_ms: float | np.ndarray | None = None,
        component: str = "tod",
        bit: int = FLAG_TIME_CONSTANT,
    ):
        """Deconvolve the time constant of the detectors from the TOD of all the
        observations

        This is a wrapper around :func:`.deconvolve_time_constant_in_observations`.
        Pass a `time_constant_ms` different from the one used in
        :meth:`.convolve_time_constant` to simulate an error in the estimate of
        the time constant.
        """
        deconvolve_time_constant_in_observations(
            observations=self.observations,
            time_constant_ms=time_constant_ms,
            component=component,
            bit=bit,
        )

    @_profile
    def add_noise(
        self,
        rng_hierarchy: RNGHierarchy | None = None,
        user_seed: int | None = None,
        noise_type: str = "one_over_f",
        component: str = "tod",
        append_to_report: bool = True,
        engine: str = "fft",
        model: str = "toast",
        correlation: dict | None = None,
    ):
        """Adds noise to tods.

        This method must be called after having set the instrument,
        the list of detectors to simulate through calls to
        :meth:`.set_instrument` and :meth:`.set_detectors`.
        Random number generators are obtained from the detector-level layer. As default it uses
        the `dets_random` field of a :class:`.Simulation` object for this.

        Parameters
        ----------
        rng_hierarchy : RNGHierarchy or None, optional
            RNG hierarchy to use. Defaults to ``self.rng_hierarchy``.
        user_seed : int or None, optional
            Alternative integer seed (ignored when ``rng_hierarchy`` is given).
        noise_type : str, optional
            ``"white"``, ``"one_over_f"`` (default), or ``"correlated"``.
        component : str, optional
            TOD attribute to add noise to. Defaults to ``"tod"``.
        append_to_report : bool, optional
            Whether to append a noise section to the simulation report.
        engine : str, optional
            Noise-generation engine (``"fft"`` or ``"ducc"``). Defaults to
            ``"fft"``.
        model : str, optional
            PSD model (``"toast"`` or ``"keshner"``). Defaults to ``"toast"``.
        correlation : dict or None, optional
            Required when ``noise_type="correlated"``.  Supported keys:

            * ``"corr_matrix"`` *(ndarray)*: full :math:`(n_{det}, n_{det})`
              symmetric positive-semi-definite correlation matrix.  When
              present, the Cholesky mixing model is used and ``"group_by"`` /
              ``"groups"`` / ``"rho"`` / ``"common_mode_type"`` are ignored.
              The diagonal should be 1 (unit variance before per-detector
              sigma scaling).
            * ``"group_by"`` *(str or None)*: name of a per-detector attribute
              on each observation (e.g. ``"wafer"``).  ``None`` puts all
              detectors in one group.  Used only when ``"corr_matrix"`` is
              absent.
            * ``"groups"`` *(array-like)*: explicit integer group-label array
              (takes precedence over ``"group_by"``).
            * ``"rho"`` *(float or array-like)*: fraction of variance in the
              common mode, in [0, 1].  Defaults to 0.25.
            * ``"common_mode_type"`` *(str)*: PSD shape of the common-mode
              stream, ``"one_over_f"`` (default) or ``"white"``.
        """

        if rng_hierarchy is None:
            rng_hierarchy = self.rng_hierarchy
        dets_random = rng_hierarchy.get_detector_level_generators_on_rank(
            self.mpi_comm.rank
        )

        add_noise_to_observations(
            observations=self.observations,
            noise_type=noise_type,
            dets_random=dets_random,
            user_seed=user_seed,
            component=component,
            engine=engine,
            model=model,
            correlation=correlation,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_noise.md",
                noise_type="white + 1/f " if noise_type == "one_over_f" else "white",
            )

    def check_valid_splits(self, detector_splits, time_splits):
        """
        Wrapper around :meth:`litebird_sim.check_valid_splits`. Checks that the splits
        are valid on the observations.
        """
        try:
            check_valid_splits(self.observations, detector_splits, time_splits)
        except ValueError as e:
            raise ValueError(f"Invalid splits:\n{e}")
        except AssertionError as e:
            raise AssertionError(
                f"The splits are not compatible with the observations:\n{e}"
            )

    @_profile
    def make_pair_differenced_map(
        self,
        nside: int,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        components: str | list[str] = "tod",
        detector_split: str = "full",
        time_split: str = "full",
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        flags: str | list[str] | None = None,
        flag_mask: int | None = None,
    ) -> PairDifferencingResult:
        """QU pair-differencing map-maker.

        Differences the TOD for each T/B detector pair in ``sim.observations``
        and solves for the Q and U Stokes parameters only.

        The local detectors in every observation must be arranged in T/B pairs
        sharing the same wafer and focal-plane pixel (``pol``, ``pixel``, and
        ``wafer`` attributes must be set on each observation).

        The syntax mirrors :meth:`.make_binned_map`; see
        :func:`litebird_sim.make_pair_differenced_map` for the full argument
        description.
        """

        if isinstance(components, str):
            components = [components]
        if isinstance(detector_split, list) or isinstance(time_split, list):
            raise ValueError(
                "Pass a single string for 'detector_split' and 'time_split'. "
                "Use multiple calls for multiple splits."
            )
        if detector_split != "full" or time_split != "full":
            self.check_valid_splits(detector_split, time_split)

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_pair_differenced_map.md",
                nside=nside,
                coord=str(output_coordinate_system),
            )

        return make_pair_differenced_map(
            nside=nside,
            observations=self.observations,
            output_coordinate_system=output_coordinate_system,
            components=components,
            detector_split=detector_split,
            time_split=time_split,
            pointings_dtype=pointings_dtype,
            flags=flags,
            flag_mask=flag_mask,
        )

    @_profile
    def make_pair_differenced_map_splits(
        self,
        nside: int,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        components: str | list[str] = "tod",
        detector_splits: str | list[str] = "full",
        time_splits: str | list[str] = "full",
        write_to_disk: bool = True,
        include_inv_covariance: bool = False,
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        flags: str | list[str] | None = None,
        flag_mask: int | None = None,
    ) -> list[str] | dict[str, PairDifferencingResult]:
        """Compute pair-differenced maps for multiple split combinations.

        This is a wrapper around :meth:`.make_pair_differenced_map` that loops
        over the Cartesian product of detector and time splits. With
        `include_inv_covariance`, the files also contain the covariance of
        Q and U in each pixel (the field ``invnpp`` of the result, despite the
        name).
        """

        if isinstance(components, str):
            components = [components]
        if isinstance(detector_splits, str):
            detector_splits = [detector_splits]
        if isinstance(time_splits, str):
            time_splits = [time_splits]
        if detector_splits != ["full"] or time_splits != ["full"]:
            self.check_valid_splits(detector_splits, time_splits)

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_pair_differenced_map_splits.md",
                time_split=time_splits,
                detector_split=detector_splits,
                nside=nside,
                coord=str(output_coordinate_system),
            )
        if write_to_disk:
            filenames = []
            for ds in detector_splits:
                for ts in time_splits:
                    result = make_pair_differenced_map(
                        nside=nside,
                        observations=self.observations,
                        output_coordinate_system=output_coordinate_system,
                        components=components,
                        detector_split=ds,
                        time_split=ts,
                        pointings_dtype=pointings_dtype,
                        flags=flags,
                        flag_mask=flag_mask,
                    )

                    file = f"pair_differenced_map_DET{ds}_TIME{ts}.fits"
                    names = ["Q", "U"]
                    mapp = result.binned_map

                    if include_inv_covariance:
                        inv_cov = result.invnpp.T[np.tril_indices(2)]
                        names.extend(["QQ", "QU", "UU"])
                        for idx in range(3):
                            mapp = np.append(mapp, inv_cov[idx][None, :], axis=0)

                    filenames.append(
                        self.write_healpix_map(
                            Path(file),
                            mapp,
                            column_names=names,
                            coord=coord_sys_to_healpix_string(result.coordinate_system),
                        )
                    )

            return filenames

        pair_maps = {}
        for ds in detector_splits:
            for ts in time_splits:
                pair_maps[f"{ds}_{ts}"] = make_pair_differenced_map(
                    nside=nside,
                    observations=self.observations,
                    output_coordinate_system=output_coordinate_system,
                    components=components,
                    detector_split=ds,
                    time_split=ts,
                    pointings_dtype=pointings_dtype,
                    flags=flags,
                    flag_mask=flag_mask,
                )

        return pair_maps

    @_profile
    def make_binned_map_splits(
        self,
        nside: int,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        components: str | list[str] = "tod",
        detector_splits: str | list[str] = "full",
        time_splits: str | list[str] = "full",
        write_to_disk: bool = True,
        include_inv_covariance: bool = False,
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        flags: str | list[str] | None = None,
        flag_mask: int | None = None,
    ) -> list[str] | dict[str, BinnerResult]:
        """
        Wrapper around :meth:`.make_binned_map` that allows to obtain all the splits from the
        cartesian product of the requested detector and time splits. Here, those can be
        either strings or lists of strings. The method will return a list of filenames
        where the maps have been written to disk (`include_inv_covariance` allows to save
        also the covariance of I, Q, U in each pixel, i.e., the field ``invnpp``
        of the result, despite the name). Alternatively, setting `write_to_disk=False`, it will
        return a dictionary with the results, where the keys are the strings obtained by joining
        the detector and time splits with an underscore.
        """

        if isinstance(components, str):
            components = [components]
        if isinstance(detector_splits, str):
            detector_splits = [detector_splits]
        if isinstance(time_splits, str):
            time_splits = [time_splits]
        if detector_splits != ["full"] or time_splits != ["full"]:
            self.check_valid_splits(detector_splits, time_splits)

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_binned_map_splits.md",
                time_split=time_splits,
                detector_split=detector_splits,
                nside=nside,
                coord=str(output_coordinate_system),
            )
        if write_to_disk:
            filenames = []
            for ds in detector_splits:
                for ts in time_splits:
                    result = make_binned_map(
                        nside=nside,
                        observations=self.observations,
                        output_coordinate_system=output_coordinate_system,
                        components=components,
                        detector_split=ds,
                        time_split=ts,
                        flags=flags,
                        flag_mask=flag_mask,
                        pointings_dtype=pointings_dtype,
                    )
                    file = f"binned_map_DET{ds}_TIME{ts}.fits"
                    names = ["I", "Q", "U"]
                    mapp = result.binned_map
                    if include_inv_covariance:
                        # The upper triangle of the symmetric 3×3 matrices
                        rows, cols = np.triu_indices(3)
                        names.extend(["II", "IQ", "IU", "QQ", "QU", "UU"])
                        mapp = np.concatenate(
                            [mapp, result.invnpp[:, rows, cols].T], axis=0
                        )
                    filenames.append(
                        self.write_healpix_map(
                            Path(file),
                            mapp,
                            column_names=names,
                            coord=coord_sys_to_healpix_string(result.coordinate_system),
                        )
                    )
            return filenames
        else:
            binned_maps = {}
            for ds in detector_splits:
                for ts in time_splits:
                    binned_maps[f"{ds}_{ts}"] = make_binned_map(
                        nside=nside,
                        observations=self.observations,
                        output_coordinate_system=output_coordinate_system,
                        components=components,
                        detector_split=ds,
                        time_split=ts,
                        flags=flags,
                        flag_mask=flag_mask,
                        pointings_dtype=pointings_dtype,
                    )
        return binned_maps

    @_profile
    def make_binned_map(
        self,
        nside: int,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        components: str | list[str] = "tod",
        detector_split: str = "full",
        time_split: str = "full",
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        flags: str | list[str] | None = None,
        flag_mask: int | None = None,
    ) -> BinnerResult:
        """
        Bins the tods of `sim.observations` into maps.
        The syntax mimics the one of :meth:`litebird_sim.make_binned_map`
        """

        if isinstance(components, str):
            components = [components]
        if isinstance(detector_split, list) or isinstance(time_split, list):
            msg = "You must use 'make_binned_map_splits' if you want lists of splits!"
            raise ValueError(msg)
        if detector_split != "full" or time_split != "full":
            self.check_valid_splits(detector_split, time_split)

        if append_to_report and self.mpi_comm.rank == 0:
            self._append_template_to_report(
                "report_binned_map.md",
                nside=nside,
                coord=str(output_coordinate_system),
            )

        return make_binned_map(
            nside=nside,
            observations=self.observations,
            output_coordinate_system=output_coordinate_system,
            components=components,
            detector_split=detector_split,
            time_split=time_split,
            flags=flags,
            flag_mask=flag_mask,
            pointings_dtype=pointings_dtype,
        )

    @_profile
    def make_h_maps(
        self,
        nside: int,
        n_m_couples: np.ndarray = np.array(np.meshgrid([0, 2, 4], [0])).T.reshape(
            -1, 2
        ),
        hwp: HWP | None = None,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        detector_split: str = "full",
        time_split: str = "full",
        pointings_dtype=np.float64,
        save_to_file: bool = True,
        output_directory: str = "./h_n_maps",
        *,
        keep_maps: bool = True,
    ) -> HMapsResult:
        """
        Computes the Hn maps from the pointings  of `sim.observations`.
        This is a wrapper around :func:`litebird_sim.mapmaking.make_h_maps`.

        Set ``keep_maps=False`` with ``save_to_file=True`` to write detector
        files progressively and return their paths in ``result.filenames``
        without retaining the maps. All simulation processes must participate,
        including processes without local observations.

        """
        return make_h_maps(
            observations=self.observations,
            nside=nside,
            n_m_couples=n_m_couples,
            hwp=hwp,
            output_coordinate_system=output_coordinate_system,
            detector_split=detector_split,
            time_split=time_split,
            pointings_dtype=pointings_dtype,
            save_to_file=save_to_file,
            output_directory=output_directory,
            keep_maps=keep_maps,
            comm=self.mpi_comm,
        )

    def _impose_and_check_full_split(self, detector_splits, time_splits):
        """
        Impose the full split if it is not present in the splits.
        Also, make it the first computed split.
        """
        if "full" not in detector_splits:
            detector_splits.insert(0, "full")
        else:
            detector_splits.remove("full")
            detector_splits.insert(0, "full")
        if "full" not in time_splits:
            time_splits.insert(0, "full")
        else:
            time_splits.remove("full")
            time_splits.insert(0, "full")

    @_profile
    def make_destriped_map_splits(
        self,
        nside: int,
        params: DestriperParameters = DestriperParameters(),
        components: str | list[str] = "tod",
        detector_splits: str | list[str] = "full",
        time_splits: str | list[str] = "full",
        keep_weights: bool = False,
        keep_pixel_idx: bool = False,
        keep_pol_angle_rad: bool = False,
        callback: Any = destriper_log_callback,
        callback_kwargs: dict[Any, Any] | None = None,
        write_to_disk: bool = True,
        recycle_baselines: bool = False,
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        flags: str | list[str] | None = None,
        flag_mask: int | None = None,
    ) -> list[str] | dict[str, DestriperResult]:
        """
        Wrapper around :meth:`.make_destriped_map` that allows to obtain all the splits from the
        cartesian product of the requested detector and time splits. Here, those can be either
        strings or lists of strings. The method will return a list of filenames where the
        maps have been written to disk (`include_inv_covariance` allows to save also the
        covariance of I, Q, U in each pixel, despite the name). Alternatively, setting `write_to_disk=False`, it will return a dictionary
        with the results, where the keys are the strings obtained by joining the detector and time
        splits with an underscore.
        """

        if isinstance(components, str):
            components = [components]
        if isinstance(detector_splits, str):
            detector_splits = [detector_splits]
        if isinstance(time_splits, str):
            time_splits = [time_splits]
        if detector_splits != ["full"] or time_splits != ["full"]:
            self.check_valid_splits(detector_splits, time_splits)

        if recycle_baselines:
            self._impose_and_check_full_split(detector_splits, time_splits)

        if write_to_disk:
            filenames = []
            baselines = None
            recycled_convergence = False
            for ds in detector_splits:
                for ts in time_splits:
                    result = make_destriped_map(
                        nside=nside,
                        observations=self.observations,
                        pointings=None,
                        params=params,
                        components=components,
                        detector_split=ds,
                        time_split=ts,
                        flags=flags,
                        flag_mask=flag_mask,
                        baselines_list=baselines,
                        recycled_convergence=recycled_convergence,
                        keep_weights=keep_weights,
                        keep_pixel_idx=keep_pixel_idx,
                        keep_pol_angle_rad=keep_pol_angle_rad,
                        callback=callback,
                        callback_kwargs=callback_kwargs,
                        pointings_dtype=pointings_dtype,
                    )
                    if recycle_baselines and f"{ds}_{ts}" == "full_full":
                        baselines = result.baselines
                        recycled_convergence = result.converged

                    if append_to_report:
                        self._build_and_append_destriped_report(
                            "report_destriper_splits.md", ts, ds, result
                        )

                    dest_file = f"DET{ds}_TIME{ts}_destriper_results.fits"
                    base_file = (
                        f"DET{ds}_TIME{ts}_baselines_mpi{MPI_COMM_WORLD.rank:04d}.fits"
                    )
                    save_destriper_results(
                        result,
                        output_folder=self.base_path,
                        custom_dest_file=dest_file,
                        custom_base_file=base_file,
                    )
                    filenames.append((dest_file, base_file))
            del baselines
            return filenames
        else:
            destriped_maps = {}
            baselines = None
            recycled_convergence = False
            for ds in detector_splits:
                for ts in time_splits:
                    destriped_maps[f"{ds}_{ts}"] = make_destriped_map(
                        nside=nside,
                        observations=self.observations,
                        pointings=None,
                        params=params,
                        components=components,
                        detector_split=ds,
                        time_split=ts,
                        flags=flags,
                        flag_mask=flag_mask,
                        baselines_list=baselines,
                        recycled_convergence=recycled_convergence,
                        keep_weights=keep_weights,
                        keep_pixel_idx=keep_pixel_idx,
                        keep_pol_angle_rad=keep_pol_angle_rad,
                        callback=callback,
                        callback_kwargs=callback_kwargs,
                        pointings_dtype=pointings_dtype,
                    )
                    if recycle_baselines and f"{ds}_{ts}" == "full_full":
                        baselines = destriped_maps[f"{ds}_{ts}"].baselines
                        recycled_convergence = destriped_maps[f"{ds}_{ts}"].converged

                    if append_to_report:
                        self._build_and_append_destriped_report(
                            "report_destriper_splits.md",
                            ts,
                            ds,
                            destriped_maps[f"{ds}_{ts}"],
                        )
            del baselines
        return destriped_maps

    @_profile
    def make_destriped_map(
        self,
        nside: int,
        params: DestriperParameters = DestriperParameters(),
        components: str | list[str] = "tod",
        detector_split: str = "full",
        time_split: str = "full",
        keep_weights: bool = False,
        keep_pixel_idx: bool = False,
        keep_pol_angle_rad: bool = False,
        callback: Any = destriper_log_callback,
        callback_kwargs: dict[Any, Any] | None = None,
        pointings_dtype=np.float64,
        append_to_report: bool = True,
        flags: str | list[str] | None = None,
        flag_mask: int | None = None,
    ) -> DestriperResult:
        """
        Bins the tods of `sim.observations` into maps.
        The syntax mimics the one of :meth:`litebird_sim.make_binned_map`
        """

        if isinstance(components, str):
            components = [components]

        if isinstance(detector_split, list) or isinstance(time_split, list):
            msg = (
                "You must use 'make_destriped_map_splits' if you want lists of splits!"
            )
            raise ValueError(msg)
        if detector_split != "full" or time_split != "full":
            self.check_valid_splits(detector_split, time_split)

        results = make_destriped_map(
            nside=nside,
            observations=self.observations,
            pointings=None,
            params=params,
            components=components,
            detector_split=detector_split,
            time_split=time_split,
            flags=flags,
            flag_mask=flag_mask,
            keep_weights=keep_weights,
            keep_pixel_idx=keep_pixel_idx,
            keep_pol_angle_rad=keep_pol_angle_rad,
            callback=callback,
            callback_kwargs=callback_kwargs,
            pointings_dtype=pointings_dtype,
        )

        if append_to_report:
            self._build_and_append_destriped_report(
                "report_destriper.md", detector_split, time_split, results
            )

        return results

    def _build_and_append_destriped_report(
        self,
        template_file: str,
        detector_split: str,
        time_split: str,
        results: DestriperResult,
    ):

        if results.params.samples_per_baseline is not None:
            fig, ax = plt.subplots()
            ax.set_xlabel("Iteration number")
            ax.set_ylabel("Residual [K]")
            ax.set_title("CG convergence of the destriper")
            ax.semilogy(
                np.arange(len(results.history_of_stopping_factors)),
                results.history_of_stopping_factors,
                "ko-",
            )
            cg_plot_filename = f"destriper-DET{detector_split}-TIME{time_split}-cg-convergence-{uuid4()}.png"

            self._append_template_to_report(
                template_file,
                detector_split=detector_split,
                time_split=time_split,
                results=results,
                history_of_stopping_factors=[
                    float(x) for x in results.history_of_stopping_factors
                ],
                bytes_in_cholesky_matrices=results.nobs_matrix_cholesky.nbytes,
                cg_plot_filename=cg_plot_filename,
                figures=[
                    # Using uuid4() we can have more than one section
                    # about “destriping” in the report
                    (fig, cg_plot_filename),
                ],
            )
        else:
            self._append_template_to_report(
                template_file,
                detector_split=detector_split,
                time_split=time_split,
                results=results,
                bytes_in_cholesky_matrices=results.nobs_matrix_cholesky.nbytes,
            )

    @_profile
    def make_brahmap_gls_map(
        self,
        nside: int,
        components: str | list[str] = "tod",
        pointing_flag: np.ndarray | None = None,
        inv_noise_cov_operator=None,
        threshold: float = 1.0e-5,
        pointings_dtype=np.float64,
        gls_params: Optional["brahmap.LBSimGLSParameters"] = None,  # noqa
        append_to_report: bool = True,
    ) -> Union[
        "brahmap.LBSimGLSResult",  # noqa
        tuple["brahmap.LBSimProcessTimeSamples", "brahmap.LBSimGLSResult"],  # noqa
    ]:
        """Wrapper to the GLS map-maker of BrahMap.

        For details, see the low-level interface in :func:`litebird_sim.mapmaking.brahmap_gls`.
        """
        brahmap_result = make_brahmap_gls_map(
            nside=nside,
            observations=self.observations,
            components=components,
            hwp=self.hwp,
            pointings_flag=pointing_flag,
            inv_noise_cov_operator=inv_noise_cov_operator,
            threshold=threshold,
            pointings_dtype=pointings_dtype,
            gls_params=gls_params,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            import brahmap  # noqa

            brahmap_version = getattr(brahmap, "__version__", "unknown")
            brahmap_hash = getattr(brahmap, "__git_hash__", "unknown")
            self._append_template_to_report(
                "report_brahmap.md",
                brahmap_version=brahmap_version,
                brahmap_hash=brahmap_hash,
                gls_params=gls_params,
                gls_result=brahmap_result[1]
                if isinstance(brahmap_result, tuple)
                else brahmap_result,
            )

        return brahmap_result

    @_profile
    def make_sanepic_gls_map(
        self,
        nside: int,
        components: str | list[str] = "tod",
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        params: "pysanepic.GLSParameters | None" = None,
        pointings_dtype=np.float64,
        nthreads: int | None = None,
        noise_model: str = "toast",
        flags: str | list[str] | None = None,
        noise: dict | None = None,
        correlation: dict | None = None,
        calibration: "pysanepic.CalibrationParameters | None" = None,
        dipole_component: str | None = None,
        sky_model=None,
        templates: dict | None = None,
        template_covariance: bool = False,
        pointing_form: str = "auto",
        verbose: bool = False,
        append_to_report: bool = True,
        flag_mask: int | None = None,
    ) -> "pysanepic.MapResult":
        """Wrapper to the GLS map-maker of pysanepic (1/f noise).

        For details, see the low-level interface :func:`.make_sanepic_gls_map`.
        """
        result = make_sanepic_gls_map(
            nside=nside,
            observations=self.observations,
            hwp=self.hwp,
            components=components,
            output_coordinate_system=output_coordinate_system,
            params=params,
            pointings_dtype=pointings_dtype,
            nthreads=nthreads,
            noise_model=noise_model,
            flags=flags,
            flag_mask=flag_mask,
            noise=noise,
            correlation=correlation,
            calibration=calibration,
            dipole_component=dipole_component,
            sky_model=sky_model,
            templates=templates,
            template_covariance=template_covariance,
            pointing_form=pointing_form,
            verbose=verbose,
            comm=self.mpi_comm,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            import pysanepic  # noqa

            self._append_template_to_report(
                "report_sanepic.md",
                sanepic_version=getattr(pysanepic, "__version__", "unknown"),
                params=params or pysanepic.GLSParameters(),
                result=result,
            )

        return result

    @_profile
    def compute_sanepic_beam_templates(
        self,
        sky_model,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        offsets: bool = True,
        ellipticity: bool = True,
        dtype=np.float64,
        pointings_dtype=np.float64,
        nthreads: int | None = None,
    ) -> dict:
        """Beam templates (pointing offsets, ellipticity) for the pysanepic
        map-maker, stored as TOD components of the observations.

        For details, see the low-level interface :func:`.compute_sanepic_beam_templates`.
        """
        return compute_sanepic_beam_templates(
            observations=self.observations,
            sky_model=sky_model,
            hwp=self.hwp,
            output_coordinate_system=output_coordinate_system,
            offsets=offsets,
            ellipticity=ellipticity,
            dtype=dtype,
            pointings_dtype=pointings_dtype,
            nthreads=nthreads,
            comm=self.mpi_comm,
        )

    @_profile
    def estimate_sanepic_noise(
        self,
        result: "pysanepic.MapResult",
        components: str | list[str] = "tod",
        flags: str | list[str] | None = None,
        chunk_s: float = 86400.0,
        nbins: int = 60,
        fit: str | None = None,
        pointings_dtype=np.float64,
        nthreads: int | None = None,
        correlation: dict | None = None,
        n_modes: int = 1,
        flag_mask: int | None = None,
        dipole_component: str | None = None,
    ) -> dict:
        """Noise spectra of the detectors from the residual of a pysanepic map.

        For details, see the low-level interface :func:`.estimate_sanepic_noise`.
        """
        return estimate_sanepic_noise(
            result=result,
            observations=self.observations,
            hwp=self.hwp,
            components=components,
            flags=flags,
            flag_mask=flag_mask,
            chunk_s=chunk_s,
            nbins=nbins,
            fit=fit,
            pointings_dtype=pointings_dtype,
            nthreads=nthreads,
            correlation=correlation,
            n_modes=n_modes,
            dipole_component=dipole_component,
            comm=self.mpi_comm,
        )

    @_profile
    def write_observations(
        self,
        subdir_name: None | str = "tod",
        append_to_report: bool = True,
        **kwargs,
    ) -> list[Path]:
        """Write a set of observations as HDF5

        This function is a wrapper to :func:`.write_list_of_observations` that saves
        the observations associated with the simulation to a subdirectory within the
        output path of the simulation. The subdirectory is named `subdir_name`; if
        you want to avoid creating a subdirectory, just pass an empty string or None.

        This function only writes HDF5 for the observations that belong to the current
        MPI process. If you have distributed the observations over several processes,
        you must call this function on each MPI process.

        For a full explanation of the available parameters, see the documentation for
        :func:`.write_list_of_observations`.
        """

        if subdir_name:
            tod_path = self.base_path / subdir_name
            # Ensure that the subdirectory exists
            tod_path.mkdir(exist_ok=True)
        else:
            tod_path = self.base_path

        file_list = write_list_of_observations(
            observations=self.observations, path=tod_path, **kwargs
        )

        if append_to_report:
            self.append_to_report(
                """
    ## TOD files

    {% if file_list %}
    The following files containing Time-Ordered Data (TOD) have been written:

    {% for file in file_list %}
    - {{ file }}
    {% endfor %}
    {% else %}
    No TOD files have been written to disk.
    {% endif %}
    """,
                file_list=file_list,
            )

        return file_list

    @_profile
    def read_observations(
        self,
        path: Path | None = None,
        subdir_name: str = "tod",
        **kwargs,
    ):
        """Read a list of observations from a set of files in a simulation

        This function is a wrapper around the function :func:`.read_list_of_observations`.
        It reads all the HDF5 files that are present in the directory whose name is
        `subdir_name` and is a child of `path`, and it stores them in the
        :class:`.Simulation` object `sim`.

        If `path` is not specified, the default is to use the value of ``sim.base_path``;
        this is meaningful if you are trying to read back HDF5 files that have been saved
        earlier in the same session.
        """
        if path is None:
            path = self.base_path

        obs = read_list_of_observations(
            file_name_list=list((path / subdir_name).glob("**/*.h5")), **kwargs
        )
        self.observations = obs

    @_profile
    def apply_gaindrift(
        self,
        drift_params: GainDriftParams | None = None,
        user_seed: int | None = None,
        component: str = "tod",
        append_to_report: bool = True,
        rng_hierarchy: RNGHierarchy | None = None,
    ):
        """
        Apply gain drift to all observations.

        This method injects gain drift effects into the time-ordered data (TOD)
        of each detector in each observation. The drift model can be either linear
        or thermal, with parameters specified through a `GainDriftParams` object.
        Random number generators are obtained from the detector-level layer. As default it uses
        the `dets_random` field of a :class:`.Simulation` object for this.

        Parameters
        ----------
        drift_params : GainDriftParams, optional
            Parameters defining the drift behavior (linear or thermal). If not
            provided, default values are used.
        user_seed : int, optional
            Optional seed for random generation of drift parameters. If None,
            a default seed may be used.
        component : str
            Name of the TOD component to which gain drift is applied.
        append_to_report : bool
            Whether to include a detailed gain drift configuration summary in
            the final report.
        rng_hierarchy : RNGHierarchy, optional
            RNG hierarchy used to generate per-detector drift noise. If not
            provided, defaults to `self.rng_hierarchy`.

        Raises
        ------
        RuntimeError
            If no observations are defined or instrument is not properly configured.
        """
        if rng_hierarchy is None:
            rng_hierarchy = self.rng_hierarchy
        dets_random = rng_hierarchy.get_detector_level_generators_on_rank(
            self.mpi_comm.rank
        )
        if drift_params is None:
            drift_params = GainDriftParams()

        apply_gaindrift_to_observations(
            observations=self.observations,
            drift_params=drift_params,
            user_seed=user_seed,
            component=component,
            dets_random=dets_random,
        )

        if append_to_report and self.mpi_comm.rank == 0:
            dictionary = {
                "sampling_dist": "Gaussian" if drift_params.sampling_dist else "Uniform"
            }

            if drift_params.drift_type == GainDriftType.LINEAR_GAIN:
                dictionary["drift_type"] = "Linear"
                dictionary["linear_drift"] = True
                dictionary["calibration_period_sec"] = (
                    drift_params.calibration_period_sec
                )

            elif drift_params.drift_type == GainDriftType.THERMAL_GAIN:
                dictionary["drift_type"] = "Thermal"
                dictionary["thermal_drift"] = True

                keys_to_get = [
                    "sigma_drift",
                    "focalplane_group",
                    "oversample",
                    "fknee_drift_mHz",
                    "alpha_drift",
                    "detector_mismatch",
                    "thermal_fluctuation_amplitude_K",
                    "focalplane_Tbath_K",
                    "sampling_uniform_low",
                    "sampling_uniform_high",
                    "sampling_gaussian_loc",
                    "sampling_gaussian_scale",
                ]

                for key in keys_to_get:
                    dictionary[key] = getattr(drift_params, key)

            self._append_template_to_report(
                "report_gaindrift.md",
                component=component,
                user_seed=user_seed,
                figures=[],
                **dictionary,
            )

    @_profile
    def get_hitmap(
        self,
        nside: int,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        nest: bool = False,
        nthreads: int | None = None,
    ) -> np.ndarray:
        """
        Get the Healpix hit-count map of all the observations and detectors.

        The map counts the samples of all the observations of all the MPI
        processes, so every process must call this method and gets the same map.
        Use :meth:`.Observation.get_hitmap` for the map of one observation.

        Args:
            nside (int):
                Resolution of the returned Healpix map.
            output_coordinate_system (:class:`.CoordinateSystem`):
                Coordinate system of the map; the default (Galactic) is the same as
                the map-makers.
            nest (bool):
                Sets the Healpix ordering to NESTED instead of RING. Default: False (RING).
            nthreads: (int):
                The number of threads to use for ducc0's Healpix computations. If None,
                it is automatically obtained from NUM_THREADS_ENVVAR environment variable.

        Returns:
            np.ndarray:
                The Healpix map as a numpy array of integers.
        """

        # Start from an empty map: with MPI, some processes might have no
        # observations, but they must take part in the reduction anyway
        hitmap = np.zeros(HealpixMap.nside_to_npix(nside), dtype=np.int64)
        for cur_obs in self.observations:
            hitmap += cur_obs.get_hitmap(
                nside=nside,
                output_coordinate_system=output_coordinate_system,
                nest=nest,
                nthreads=nthreads,
            )

        if MPI_ENABLED:
            from .mpi import MPI

            self.mpi_comm.Allreduce(MPI.IN_PLACE, hitmap, MPI.SUM)

        return hitmap
