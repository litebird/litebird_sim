import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, cast

import astropy.time
import numpy as np
import numpy.typing as npt
from ducc0.healpix import Healpix_Base

from .coordinates import DEFAULT_TIME_SCALE, CoordinateSystem
from .detectors import InstrumentInfo
from .distribute import distribute_detector_blocks, distribute_evenly
from .hwp import HWP, IdealHWP
from .hwp_non_ideal import HWPFormalism, NonIdealHWP
from .input_sky import SkyInput
from .mpi import _SerialMpiCommunicator
from .pointings import DEFAULT_INTERNAL_BUFFER_SIZE_FOR_POINTINGS_MB, PointingProvider
from .scanning import RotQuaternion
from .units import Units
from .utilities import resolve_nthreads


def _center_pointings(
    pointings: npt.NDArray, nside_centering: int | None, nthreads: int | None
) -> None:
    """Move (θ, φ) in place to the center of their Healpix pixel, if requested"""
    if nside_centering is None:
        return

    nthreads = resolve_nthreads(nthreads)
    hpx = Healpix_Base(nside_centering, "RING")
    pointings[..., 0:2] = hpx.pix2ang(
        hpx.ang2pix(pointings[..., 0:2], nthreads=nthreads), nthreads=nthreads
    )


# Attributes of `Observation` renamed when the time references were made
# explicit; the old names still work for reading, with a DeprecationWarning
_DEPRECATED_OBSERVATION_ATTRIBUTES = {
    "start_time": "start_time_process",
    "start_time_global": "start_time_observation",
    "end_time_global": "end_time_observation",
    "n_samples": "n_samples_process",
    "n_samples_global": "n_samples_observation",
    "start_sample": "start_sample_observation",
}


def _deprecated_argument(old_name: str, old_value, new_name: str, new_value):
    """Return the value of a constructor argument that might use its old name"""
    if old_value is not None:
        if new_value is not None:
            raise TypeError(f"Pass either {new_name} or {old_name}, not both")
        warnings.warn(
            f"Observation({old_name}=...) is deprecated, use {new_name}",
            DeprecationWarning,
            stacklevel=3,
        )
        return old_value

    if new_value is None:
        raise TypeError(f"Observation() missing required argument '{new_name}'")
    return new_value


@dataclass
class TodDescription:
    """
    A compact descriptor for a Time-Ordered Data (TOD) field stored in an
    :class:`.Observation` object.

    This field is used to pass information about one TOD in a :class:`.Observation`
    object. It is mainly used by the method :meth:`.Simulation.create_observation`
    to figure out how much memory allocate and how to organize it.

    The class contains three fields:

    Parameters
    ----------
    name : str
        Name of the attribute created inside each :class:`.Observation`
        instance.
    units : Units
        Physical units of the TOD, expressed as an item of :class:`Units`.
    dtype : Any
        NumPy dtype used for allocating the underlying array, e.g., numpy.float32
    description : str
        Human-readable description of the TOD field.

    Notes
    -----
    This class only *describes* the TOD. Actual memory allocation is performed
    by :meth:`.Simulation.create_observations` based on the list of provided
    descriptors.
    """

    name: str
    units: Units
    dtype: Any
    description: str


class Observation:
    """An observation made by one or multiple detectors over some time window

    After construction at least the following attributes are available

    - :py:meth:`.start_time_process`
    - :py:meth:`.start_sample_observation`, the first local sample's index
      relative to the complete observation
    - :py:meth:`.n_detectors`
    - :py:meth:`.n_samples_process`
    - :py:meth:`.tod` 2D array (`n_detectors` by `n_samples)` stacking
      the times streams of the detectors.

    Unless specified, quantities refer to the local MPI portion. The time
    references distinguish the whole simulation, the complete observation,
    and the local portion:

    - :py:meth:`.start_time_simulation`, the epoch of the initial HWP angle
    - :py:meth:`.start_time_observation`
    - :py:meth:`.end_time_observation`

    Global sample and detector counts include all MPI portions:

    - :py:meth:`.n_detectors_global` `~ n_detectors * n_blocks_det`
    - :py:meth:`.n_samples_observation`, samples in the complete observation

    Following the same philosophy, :py:meth:`.get_times` returns the
    time stamps of the local time interval

    Parameters
    ----------
    detectors : int or list[dict]
        Either the number of detectors or a list of dictionaries with
        one entry for each detector. The keys of the dictionaries
        become attributes of the observation. If a detector is missing
        a key it will be set to ``nan``. If an MPI communicator is
        passed to ``comm``, ``detectors`` is relevant only on the
        ``root`` process.
    n_samples_observation : int
        The total number of samples in this observation (global, before
        any MPI splitting in time).
    start_time_observation : float or astropy.time.Time
        Start time of the observation. It can either be an
        :class:`astropy.time.Time` instance or a floating-point number.
        In the latter case, it must be expressed in seconds.
    sampling_rate_hz : float
        Sampling frequency, in Hertz.
    start_time_simulation : float or astropy.time.Time or None
        Start of the simulation, at which ``hwp.start_angle_rad`` is defined.
        Must use the same time type as ``start_time_observation``. If omitted,
        defaults to the start of this observation.
    allocate_tod : bool, optional
        If ``True`` (default), allocate the TOD arrays described by
        ``tods``. If ``False``, the corresponding attributes are
        created but set to ``None``. This can be useful for workflows
        that only need pointing or metadata.
    tods : list[TodDescription] or None, optional
        List of TOD descriptors defining which TOD arrays should be
        attached to the observation. Each :class:`.TodDescription`
        specifies:

        - ``name``: attribute name of the 2D array;
        - ``units``: physical units as a :class:`Units` item
          (e.g. ``Units.K_CMB``);
        - ``dtype``: NumPy dtype (e.g. ``numpy.float32``);
        - ``description``: human-readable description.

        If ``None``, a single TOD named ``"tod"`` with units
        ``Units.K_CMB`` and dtype ``numpy.float32`` is created.
    det_blocks_attributes : list[str] or None, optional
        List of detector attributes used to divide the detector axis of
        the TOD (and all detector-attribute arrays). For example, with
        ``det_blocks_attributes = ["wafer", "pixel"]``, detectors are
        divided into blocks such that all detectors in a block share
        the same ``wafer`` and ``pixel`` attribute.
    n_blocks_det : int, optional
        Number of blocks used to divide the detector axis of the TOD
        (and the arrays of detector attributes). Ignored if
        ``det_blocks_attributes`` is not ``None``.
    n_blocks_time : int, optional
        Number of blocks used to divide the time axis of the TOD.
        Ignored if ``det_blocks_attributes`` is not ``None``.
    comm : MPI communicator or None, optional
        Either ``None`` (do not use MPI) or an MPI communicator object,
        such as ``mpi4py.MPI.COMM_WORLD``. Its size is required to be at
        least ``n_blocks_det * n_blocks_time``.
    root : int, optional
        Rank of the process receiving the detector list when
        ``detectors`` is a list of dictionaries; otherwise ignored.

    Attributes
    ----------
    list_comm : MPI communicator or None
        Communicator over which the *list* of observations is distributed,
        ``None`` by default. :meth:`.Simulation.create_observations` sets it
        to the communicator of the simulation when
        ``split_list_over_processes=True`` (each observation is then whole on
        one process, and ``comm`` is ``None``), so that the map-makers sum
        the contributions of all the processes; there is no need to set it
        by hand.

    """

    # Dynamic attributes set via setattr_det_global/setattr_det
    det_idx: npt.NDArray
    jones_hwp: list
    quat: list
    mueller_hwp: npt.NDArray
    tod: npt.NDArray
    time_constant_ms: npt.NDArray

    # Dynamic attributes set by destriper
    destriper_weights: npt.NDArray | None
    destriper_pixel_idx: npt.NDArray | None
    destriper_pol_angle_rad: npt.NDArray | None

    # Dynamic attributes set by mapmaker
    net_ukrts: int | float | npt.NDArray
    pol_efficiency: npt.NDArray
    wafer: str | None

    # Dynamic attributes set by beam synthesis
    name: list
    channel: list
    bandcenter_ghz: npt.NDArray
    bandwidth_ghz: npt.NDArray
    fwhm_arcmin: npt.NDArray
    ellipticity: npt.NDArray
    psi_rad: npt.NDArray
    pol_angle_rad: npt.NDArray
    blms: dict | None

    # Flags of the samples, None until somebody writes them (see flags.py)
    local_flags: npt.NDArray | None
    global_flags: npt.NDArray | None

    # Dynamic attributes set by scanning
    sky: SkyInput | None

    def __init__(
        self,
        detectors: int | list[dict],
        # The defaults only permit the deprecated names below; these three
        # arguments are required
        n_samples_observation: int | None = None,
        start_time_observation: float | astropy.time.Time | None = None,
        sampling_rate_hz: float | None = None,
        allocate_tod=True,
        tods=None,
        det_blocks_attributes: list[str] | None = None,
        n_blocks_det=1,
        n_blocks_time=1,
        comm=None,
        root=0,
        start_time_simulation: float | astropy.time.Time | None = None,
        n_samples_global: int | None = None,
        start_time_global: float | astropy.time.Time | None = None,
    ):
        n_samples_observation = _deprecated_argument(
            "n_samples_global",
            n_samples_global,
            "n_samples_observation",
            n_samples_observation,
        )
        start_time_observation = _deprecated_argument(
            "start_time_global",
            start_time_global,
            "start_time_observation",
            start_time_observation,
        )
        if sampling_rate_hz is None:
            raise TypeError(
                "Observation() missing required argument 'sampling_rate_hz'"
            )

        if tods is None:
            tods = [
                TodDescription(
                    name="tod",
                    units=Units.K_CMB,
                    dtype=np.float32,
                    description="Signal",
                )
            ]

        self.comm = comm
        self.list_comm = None  # see the class docstring
        self.start_time_observation = start_time_observation
        self.start_time_simulation = (
            start_time_observation
            if start_time_simulation is None
            else start_time_simulation
        )
        if isinstance(self.start_time_simulation, astropy.time.Time) != isinstance(
            start_time_observation, astropy.time.Time
        ):
            raise ValueError(
                "start_time_simulation and start_time_observation must use the same time type"
            )
        self._n_samples_observation = n_samples_observation
        # Usually the full observation is available. A standalone HDF5 fragment
        # retains the original observation metadata but only contains this span.
        self._sample_range = range(n_samples_observation)

        if isinstance(start_time_observation, astropy.time.Time):
            delta = astropy.time.TimeDelta(
                1.0 / sampling_rate_hz, format="sec", scale=DEFAULT_TIME_SCALE
            )
        else:
            delta = 1.0 / sampling_rate_hz
        self.end_time_observation = (
            start_time_observation + n_samples_observation * delta
        )

        self._sampling_rate_hz = sampling_rate_hz
        self._det_blocks_attributes = det_blocks_attributes
        self.detector_blocks = None

        if isinstance(detectors, int):
            self._n_detectors_global = detectors
        else:
            if self.comm and self.comm.size > 1:
                self._n_detectors_global = self.comm.bcast(len(detectors), root)

                if self._det_blocks_attributes is not None:
                    n_blocks_det, n_blocks_time = self._make_detector_blocks(
                        detectors, self.comm
                    )
            else:
                self._n_detectors_global = len(detectors)

        # Name of the attributes that store an array with the value of a
        # property for each of the (local) detectors
        self._attr_det_names = []
        self._check_blocks(n_blocks_det, n_blocks_time)
        if self.comm and self.comm.size > 1:
            self._n_blocks_det = n_blocks_det
            self._n_blocks_time = n_blocks_time
        else:
            self._n_blocks_det = 1
            self._n_blocks_time = 1

        self._set_mpi_subcommunicators()

        self.tod_list = tods
        for cur_tod in self.tod_list:
            if allocate_tod:
                setattr(
                    self,
                    cur_tod.name,
                    np.zeros(
                        self._get_tod_shape(n_blocks_det, n_blocks_time),
                        dtype=cur_tod.dtype,
                    ),
                )
            else:
                setattr(self, cur_tod.name, None)

        self.local_flags = None
        self.global_flags = None

        self.setattr_det_global("det_idx", np.arange(self._n_detectors_global), root)

        self.detectors_global = []

        if self.detector_blocks is not None:
            for key in self.detector_blocks:
                self.detectors_global += self.detector_blocks[key]
        else:
            self.detectors_global = detectors

        if not isinstance(detectors, int):
            self._set_attributes_from_list_of_dict(
                cast(list, self.detectors_global), root
            )

        (
            self.start_time_process,
            self.start_sample_observation,
            self.n_samples_process,
        ) = self._get_local_start_time_start_and_n_samples()

        self.pointing_provider: PointingProvider | None = None

        # By default this is set to False, prepare_pointings() can change its value
        self.has_hwp = False
        self.hwp = None

    def __getattr__(self, name):
        # Only called when `name` is not found: existing attributes are not slowed
        # down, and `hasattr` keeps returning False for the missing ones
        new_name = _DEPRECATED_OBSERVATION_ATTRIBUTES.get(name)
        if new_name is None:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        warnings.warn(
            f"Observation.{name} is deprecated, use Observation.{new_name}",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(self, new_name)

    @property
    def sampling_rate_hz(self):
        return self._sampling_rate_hz

    @property
    def n_detectors(self):
        if self.det_idx is None:
            return 0
        else:
            return len(self.det_idx)

    def _get_local_start_time_start_and_n_samples(self):
        _, _, start, num = self._get_start_and_num(
            self._n_blocks_det, self._n_blocks_time
        )
        if self.comm:
            start = start[self.comm.rank % self._n_blocks_time]
            num = num[self.comm.rank % self._n_blocks_time]
        else:
            start = start[0]
            num = num[0]

        start += self._sample_range.start
        if isinstance(self.start_time_observation, astropy.time.Time):
            delta = astropy.time.TimeDelta(
                1.0 / self.sampling_rate_hz, format="sec", scale=DEFAULT_TIME_SCALE
            )
        else:
            delta = 1.0 / self.sampling_rate_hz

        return self.start_time_observation + start * delta, start, num

    def _set_sample_range(self, start: int, count: int) -> None:
        """Select the samples available in a file before loading its TOD arrays.

        MPI block offsets remain relative to the available span; the public
        ``start_sample_observation`` is relative to the complete observation.
        """
        if start < 0 or count < 0 or start + count > self.n_samples_observation:
            raise ValueError("Sample range falls outside the complete observation")
        self._sample_range = range(start, start + count)
        self._check_blocks(self.n_blocks_det, self.n_blocks_time)
        (
            self.start_time_process,
            self.start_sample_observation,
            self.n_samples_process,
        ) = self._get_local_start_time_start_and_n_samples()

    def _set_attributes_from_list_of_dict(
        self,
        list_of_dict: list[dict],
        root: int,
    ) -> None:
        """
        Take a list of dictionaries describing each detector and propagate them
        """
        np.testing.assert_equal(len(list_of_dict), self.n_detectors_global)

        # Turn list of dict into dict of arrays
        if not self.comm or self.comm.rank == root:
            # Build a list of all the keys in the dictionaries contained within
            # `list_of_dict` (which is a *list* of dictionaries). `keys` is a list of
            # strings like `name`, `net_ukrts`, `fknee_mhz`, etc.
            keys = list(set().union(*list_of_dict) - set(dir(self)))

            # This will be the dictionary associating each key with the
            # *array* of values for that dictionary
            dict_of_array = {cur_key: [] for cur_key in keys}

            # This array associates either np.nan or None to each type;
            # the former indicates that the value is a NumPy array, while
            # None is used for everything else
            nan_or_none = {}
            for cur_key in keys:
                for cur_det_dict in list_of_dict:
                    if cur_key in cur_det_dict:
                        try:
                            nan_or_none[cur_key] = np.nan * cur_det_dict[cur_key]
                        except TypeError:
                            nan_or_none[cur_key] = None
                        break

            # Finally, build `dict_of_array`
            for cur_det_dict in list_of_dict:
                for cur_key in keys:
                    dict_of_array[cur_key].append(
                        cur_det_dict.get(cur_key, nan_or_none[cur_key])
                    )

            # So far, dict_of_array entries are plain lists. This converts them into
            # NumPy arrays
            dict_of_array = {
                cur_key: np.array(dict_of_array[cur_key]) for cur_key in keys
            }
        else:
            keys = None
            dict_of_array = {}

        # Distribute the arrays
        if self.comm and self.comm.size > 1:
            keys = self.comm.bcast(keys)
        assert keys is not None, "Keys should not be None after broadcast."

        for cur_key in keys:
            self.setattr_det_global(cur_key, dict_of_array.get(cur_key), root)

    @property
    def n_samples_observation(self):
        """Samples in the whole observation

        For the sample count of the local TOD block ``self.tod``, use
        either ``n_samples_process`` or ``self.tod.shape[1]``.
        """
        return self._n_samples_observation

    @property
    def n_detectors_global(self):
        """Total number of detectors in the observation

        If you need the number of detectors in the local TOD block ``self.tod``,
        use either ``n_detectors`` or ``self.tod.shape[0]``.
        """
        return self._n_detectors_global

    @property
    def n_blocks_time(self):
        return self._n_blocks_time

    @property
    def n_blocks_det(self):
        return self._n_blocks_det

    def _make_detector_blocks(self, detectors, comm):
        """This function distributes the detectors in groups such that each
        group has the same set of attributes specified by the strings in
        `self._det_block_attributes`. Once the groups are made, the number of
        detector blocks is set to be the total number of detector groups,
        whereas the number of time blocks is computed using the number of
        detector blocks and the size of `comm` communicator.

        The detector blocks are stored in `self.detector_blocks`. This
        dictionary object has the tuple of `self._det_blocks_attributes` values
        as dictionary keys and the list of detectors corresponding to the key
        as dictionary values. This dictionary is sorted so that the
        group with the largest number of detectors comes first and the one with
        the fewest detectors comes last.

        Example:
            For

            ```
            detectors = [
                "000_002_123_xx_140_x",
                "000_005_321_xx_140_x",
                "000_004_456_xx_119_x",
                "000_002_654_xx_140_x",
                "000_004_789_xx_119_x",
            ]
            ```

            and `self._det_blocks_attributes = ["channel", "wafer"]`,
            `_make_detector_blocks()` will set

            ```
            self.detector_blocks = {
                ("140", "L02"): ["000_002_123_xx_140_x", "000_002_654_xx_140_x"],
                ("119", "L04"): ["000_004_456_xx_119_x", "000_004_789_xx_119_x"],
                ("140", "L05"): ["000_005_321_xx_140_x"],
            }
            ```

            and return `n_blocks_det = 3`

        Args:
            detectors (list[dict]): List of detectors

            comm: The MPI communicator

        Returns:
            n_blocks_det (int): Number of detector blocks

            n_blocks_time (int): Number of time blocks

        """
        assert self._det_blocks_attributes is not None, (
            "Detector block attributes should not be None"
        )
        self.detector_blocks = defaultdict(list)
        for det in detectors:
            key = tuple(det[attribute] for attribute in self._det_blocks_attributes)
            self.detector_blocks[key].append(det)

        self.detector_blocks = dict(
            sorted(
                self.detector_blocks.items(),
                key=lambda item: len(item[1]),
                reverse=True,
            )
        )
        n_blocks_det = len(self.detector_blocks)
        n_blocks_time = comm.size // n_blocks_det

        return n_blocks_det, n_blocks_time

    def _check_blocks(self, n_blocks_det, n_blocks_time):
        if self.comm is None:
            if n_blocks_det != 1 or n_blocks_time != 1:
                raise ValueError("Only one block allowed without an MPI comm")
        elif n_blocks_det == 0 or n_blocks_time == 0:
            raise ValueError(
                "The number of detector blocks and the number of time blocks "
                "must be must be non-zero\n"
                f"n_blocks_det = {n_blocks_det}, "
                f"n_blocks_time = {n_blocks_time}"
            )
        elif n_blocks_det > self.n_detectors_global:
            raise ValueError(
                "You can not have more detector blocks than detectors "
                f"({n_blocks_det} > {self.n_detectors_global})"
            )
        elif n_blocks_time > len(self._sample_range):
            raise ValueError(
                "You can not have more time blocks than available time samples "
                f"({n_blocks_time} > {len(self._sample_range)})"
            )
        elif self.comm.size != n_blocks_det * n_blocks_time:
            raise ValueError(
                "Number of blocks requested: n_blocks_det x n_blocks_time = "
                f"{n_blocks_det * n_blocks_time} is not equal to the number "
                f"of available MPI processes: comm.size = {self.comm.size}"
            )

    def _get_start_and_num(self, n_blocks_det, n_blocks_time):
        """Return block offsets and lengths for detectors and available samples.

        Time offsets index the available sample span. Add ``_sample_range.start``
        to express them relative to the complete observation. For ordinary
        observations the span starts at zero.
        """
        if (
            self._det_blocks_attributes is None
            or self.comm is None
            or self.comm.size == 1
        ):
            det_start, det_n = np.array(
                [
                    [span.start_idx, span.num_of_elements]
                    for span in distribute_evenly(
                        self._n_detectors_global, n_blocks_det
                    )
                ]
            ).T
        else:
            det_start, det_n = np.array(
                [
                    [span.start_idx, span.num_of_elements]
                    for span in distribute_detector_blocks(self.detector_blocks)
                ]
            ).T

        time_start, time_n = np.array(
            [
                [span.start_idx, span.num_of_elements]
                for span in distribute_evenly(len(self._sample_range), n_blocks_time)
            ]
        ).T

        return (
            np.array(det_start),
            np.array(det_n),
            np.array(time_start),
            np.array(time_n),
        )

    def _get_tod_shape(self, n_blocks_det, n_blocks_time):
        """Return what the shape of ``self.tod`` will be if the blocks are set
        or changed to the values passed as arguments
        """
        if self.comm is None:
            # Observation not spread across MPI processes -> only one block
            return (self._n_detectors_global, len(self._sample_range))

        _, det_n, _, time_n = self._get_start_and_num(n_blocks_det, n_blocks_time)

        try:
            return (
                det_n[self.comm.rank // n_blocks_time],
                time_n[self.comm.rank % n_blocks_time],
            )
        except IndexError:
            return (0, 0)

    def set_n_blocks(self, n_blocks_det=1, n_blocks_time=1):
        """Change the number of blocks

        Args:
            n_blocks_det (int): new number of blocks in the detector direction
            n_blocks_time (int): new number of blocks in the time direction
        """
        # Checks and preliminaries
        self._check_blocks(n_blocks_det, n_blocks_time)
        if self.comm is None or self.comm.size == 1:
            return

        # Flags are allocated lazily: if any process has them, allocate them
        # on all the others, since all must take part in the redistribution
        from mpi4py.MPI import LOR
        from mpi4py.util.dtlib import from_numpy_dtype

        from .flags import get_global_flags, get_local_flags

        if self.comm.allreduce(self.local_flags is not None, op=LOR):
            get_local_flags(self)
        if self.comm.allreduce(self.global_flags is not None, op=LOR):
            get_global_flags(self)

        # Global start indices and number of elements of both the old and new
        # blocking scheme
        (
            det_start_sends,
            _,
            time_start_sends,
            time_num_sends,
        ) = self._get_start_and_num(self.n_blocks_det, self.n_blocks_time)
        (
            det_start_recvs,
            _,
            time_start_recvs,
            time_num_recvs,
        ) = self._get_start_and_num(n_blocks_det, n_blocks_time)

        # Prepare a matrix with the message sizes to be sent/received
        # For a given row, ith old block sends counts[i, j] elements to
        # the jth new block
        counts = (
            np.append(time_start_recvs, len(self._sample_range))[1:]
            - time_start_sends[:, None]
        )
        counts = np.where(counts < 0, 0, counts)
        counts = np.where(
            counts > time_num_sends[:, np.newaxis],
            time_num_sends[:, np.newaxis],
            counts,
        )
        counts = np.where(counts > time_num_recvs, time_num_recvs, counts)
        cum_counts = np.cumsum(counts, 1)
        excess = cum_counts - time_num_sends[:, np.newaxis]
        for i in range(self.n_blocks_time):
            for j in range(n_blocks_time):
                if excess[i, j] > 0:
                    counts[i, j] -= excess[i, j]
                    counts[i, j + 1 :] = 0
                    break

        assert np.all(counts.sum(0) == time_num_recvs)
        assert np.all(counts.sum(1) == time_num_sends)

        names = [cur_tod_def.name for cur_tod_def in self.tod_list]
        if self.local_flags is not None:
            names.append("local_flags")

        for cur_name in names:
            cur_tod = getattr(self, cur_name)
            mpi_dtype = from_numpy_dtype(cur_tod.dtype)

            new_tod = np.zeros(
                self._get_tod_shape(n_blocks_det, n_blocks_time), dtype=cur_tod.dtype
            )

            # Move the tod to the new blocks (new_tod) row by row.
            for d in range(self.n_detectors_global):
                # Get the ranks of the processes involved in the send and in the
                # receive. and create a communicator for them
                first_sender = (
                    np.where(d >= det_start_sends)[0][-1] * self.n_blocks_time
                )
                first_recver = np.where(d >= det_start_recvs)[0][-1] * n_blocks_time
                is_rank_in_row = (
                    first_sender <= self.comm.rank < first_sender + self.n_blocks_time
                    or first_recver <= self.comm.rank < first_recver + n_blocks_time
                )

                comm_row = self.comm.Split(int(is_rank_in_row))
                if not is_rank_in_row:
                    continue  # Process not involved, move to the next row

                # first_sender and first_recver to the row ranks
                rank_gap = max(
                    first_recver - first_sender - self.n_blocks_time - 1,
                    first_sender - first_recver - n_blocks_time - 1,
                    0,
                )
                if first_sender < first_recver:
                    first_recver -= first_sender + rank_gap
                    first_sender = 0
                else:
                    first_sender -= first_recver + rank_gap
                    first_recver = 0

                # Prepare send data
                send_counts = np.zeros(comm_row.size, dtype=np.int32)
                i_block = comm_row.rank - first_sender
                if 0 <= i_block < self.n_blocks_time:
                    send_counts[first_recver : first_recver + n_blocks_time] = counts[
                        comm_row.rank - first_sender
                    ]
                send_disp = np.zeros_like(send_counts)
                np.cumsum(send_counts[:-1], out=send_disp[1:])
                try:
                    send_buff = cur_tod[
                        d - det_start_sends[self.comm.rank // self.n_blocks_time]
                    ]
                except IndexError:
                    send_buff = None
                send_data = [send_buff, send_counts, send_disp, mpi_dtype]

                # recv
                recv_counts = np.zeros(comm_row.size, dtype=np.int32)
                i_block = comm_row.rank - first_recver
                if 0 <= i_block < n_blocks_time:
                    recv_counts[first_sender : first_sender + self.n_blocks_time] = (
                        counts[:, i_block]
                    )

                recv_disp = np.zeros_like(recv_counts)
                np.cumsum(recv_counts[:-1], out=recv_disp[1:])

                try:
                    recv_buff = new_tod[
                        d - det_start_recvs[self.comm.rank // n_blocks_time]
                    ]
                except IndexError:
                    recv_buff = None
                recv_data = [recv_buff, recv_counts, recv_disp, mpi_dtype]

                comm_row.Alltoallv(send_data, recv_data)

            setattr(self, cur_name, new_tod)

        if self.global_flags is not None:
            self.global_flags = self._redistribute_global_flags(
                counts, n_blocks_det, n_blocks_time
            )

        is_in_old_fist_col = self.comm.rank % self._n_blocks_time == 0
        is_in_old_fist_col &= self.comm.rank // self._n_blocks_time < self._n_blocks_det
        comm_first_col = self.comm.Split(int(is_in_old_fist_col))

        self._n_blocks_det = n_blocks_det
        self._n_blocks_time = n_blocks_time

        # Update the sub-communicators
        self._set_mpi_subcommunicators()

        for name in self._attr_det_names:
            info = None
            if is_in_old_fist_col:
                info = comm_first_col.gather(getattr(self, name))
                if self.comm.rank == 0:
                    info = np.concatenate(info)
            self.setattr_det_global(name, info)

        (
            self.start_time_process,
            self.start_sample_observation,
            self.n_samples_process,
        ) = self._get_local_start_time_start_and_n_samples()

    def _redistribute_global_flags(self, counts, n_blocks_det, n_blocks_time):
        """Move ``global_flags`` to the time blocks of the new layout

        The flags are the same for all the detector blocks: the old processes
        of the first detector block send them to all the new processes.
        ``counts[i, j]`` is the number of samples that the old time block
        ``i`` sends to the new time block ``j``.
        """
        from mpi4py.util.dtlib import from_numpy_dtype

        mpi_dtype = from_numpy_dtype(self.global_flags.dtype)
        rank = self.comm.rank

        send_counts = np.zeros(self.comm.size, dtype=np.int32)
        send_disp = np.zeros_like(send_counts)
        if rank < self._n_blocks_time:
            offsets = np.cumsum(counts[rank]) - counts[rank]
            for new_rank in range(n_blocks_det * n_blocks_time):
                send_counts[new_rank] = counts[rank, new_rank % n_blocks_time]
                send_disp[new_rank] = offsets[new_rank % n_blocks_time]

        recv_counts = np.zeros(self.comm.size, dtype=np.int32)
        recv_disp = np.zeros_like(recv_counts)
        if rank < n_blocks_det * n_blocks_time:
            recv_counts[: self._n_blocks_time] = counts[:, rank % n_blocks_time]
            np.cumsum(recv_counts[:-1], out=recv_disp[1:])

        new_flags = np.zeros(
            self._get_tod_shape(n_blocks_det, n_blocks_time)[1],
            dtype=self.global_flags.dtype,
        )
        self.comm.Alltoallv(
            [self.global_flags, send_counts, send_disp, mpi_dtype],
            [new_flags, recv_counts, recv_disp, mpi_dtype],
        )
        return new_flags

    def setattr_det(self, name, info):
        """Add a piece of information about the detectors

        Store ``info`` as the attribute ``name`` of the observation.
        The difference with respect to ``self.name = info``, relevant only
        in MPI programs, are

         * ``info`` is assumed to contain a number of elements equal to
           ``self.tod.shape[0]`` and to have the same order (``info[i]`` is a
           property of ``self.tod[i]``)
         * When changing ``n_blocks_det``, :py:meth:`.set_n_blocks` is aware of
           ``name`` and will redistribute ``info`` in such a way that
           ``self.name[i]`` is a property of ``self.tod[i]`` in the new block
           distribution

        Args:
            name (str): Name of the detector information
            info (array): Information to be stored in the attribute ``name``.
                The array must contain one entry for each *local* detector.

        """
        self._attr_det_names.append(name)
        assert len(info) == self.n_detectors
        setattr(self, name, info)

    def setattr_det_global(self, name, info, root=0):
        """Add a piece of information on the detectors

        Variant of :py:meth:`.setattr_det` to be used when the information
        comes from a single MPI rank (``root``). In particular,

         * In the ``root`` process, ``info`` is required to have
           ``n_detectors_global`` elements (not ``self.tod.shape[1]``).
           For other processes info is irrelevant
         * ``info`` is scattered from the ``root`` rank to the relevant
           processes in ``self.comm`` so that ``self.name`` will have
           ``self.tod.shape[0]`` elements on all the processes  and
           ``self.name[i]`` is a property of ``self.tod[i]``
         * When changing ``n_blocks_det``, :py:meth:`.set_n_blocks` is aware of
           ``name`` and will redistribute ``info`` in such a way that
           ``self.name[i]`` is a property of ``self.tod[i]`` in the new block
           distribution

        Args:
            name (str): Name of the information
            info (array): Array containing ``n_detectors_global`` entries.
                Relevant only for thr ``root`` process
            root (int): Rank of the root process

        """
        if name not in self._attr_det_names:
            self._attr_det_names.append(name)

        if not self.comm or self.comm.size == 1:
            assert len(info) == self.n_detectors_global
            setattr(self, name, info)
            return

        from mpi4py.MPI import Intracomm

        my_col = self.comm.rank % self._n_blocks_time
        root_col = root // self._n_blocks_det
        assert isinstance(self.comm_time_block, Intracomm)
        if my_col == root_col:
            if self.comm.rank == root:
                starts, nums, _, _ = self._get_start_and_num(
                    self._n_blocks_det, self._n_blocks_time
                )
                info = [info[s : s + n] for s, n in zip(starts, nums)]

            info = self.comm_time_block.scatter(info, root)

        assert isinstance(self.comm_det_block, Intracomm)
        info = self.comm_det_block.bcast(info, root_col)
        if self.tod_list:
            # Get the first TOD attribute defined in the list
            tod_data = getattr(self, self.tod_list[0].name)
            # Only perform the length consistency check if the TOD array is actually allocated
            if tod_data is not None:
                assert len(info) == len(tod_data), (
                    f"Metadata {name} length ({len(info)}) mismatch with TOD length ({len(tod_data)})"
                )

        setattr(self, name, info)

    def get_delta_time(self) -> float | astropy.time.TimeDelta:
        """Return the time interval between two consecutive samples in this observation

        Depending whether the field ``start_time_process`` of the :class:`.Observation` object
        is a ``float`` or a ``astropy.time.Time`` object, the return value is either a
        ``float`` (in seconds) or an instance of ``astropy.time.TimeDelta``. See also
        :meth:`.get_time_span`."""

        delta = 1.0 / self.sampling_rate_hz
        if isinstance(self.start_time_process, astropy.time.Time):
            delta = astropy.time.TimeDelta(delta, format="sec", scale="tdb")

        return delta

    def get_time_span(self) -> float | astropy.time.TimeDelta:
        """Return the temporal length of the current observation

        This method can either return a ``float`` (in seconds) or a
        ``astropy.time.TimeDelta`` object, depending whether the field ``start_time_process``
        of the :class:`.Observation` object is a ``float`` or a
        ``astropy.time.Time`` instance. See also :meth:`.get_delta_time`."""
        return self.get_delta_time() * self.n_samples_process

    def get_times(self, normalize=False, astropy_times=False):
        """Return a vector containing the time of each sample in the observation

        The measure unit of the result depends on the value of
        `astropy_times`: if it's true, times are returned as
        `astropy.time.Time` objects, which can be converted to several
        units (MJD, seconds, etc.); if `astropy_times` is false (the
        default), times are expressed in seconds. In the latter case,
        you should interpret these times as sidereal.

        If `normalize=True`, times are seconds since the start of the complete
        observation. A local MPI block or a file fragment can therefore start
        after zero. This flag requires that `astropy_times=False`.

        This can be a costly operation; you should cache this result
        if you plan to use it in your code, instead of calling this
        method over and over again.

        Note for MPI-parallel codes: the times returned are only those of the
        local portion of the data. This means that

         * the size of the returned array is ``n_samples_process``, smaller than
           ``n_samples_observation`` whenever there is more than one time-block
         * ``self.tod * self.get_times()`` is a meaningless but always
           allowed operation
        """
        if normalize:
            assert not astropy_times, (
                "you cannot pass astropy_times=True *and* normalize=True"
            )

            return (
                np.arange(self.n_samples_process) + self.start_sample_observation
            ) / self.sampling_rate_hz

        if astropy_times:
            assert isinstance(self.start_time_process, astropy.time.Time), (
                "to use astropy_times=True you must specify an astropy.time.Time "
                "object in Observation.__init__"
            )
            delta = self.get_delta_time()
            return self.start_time_process + np.arange(self.n_samples_process) * delta

        if isinstance(self.start_time_process, astropy.time.Time):
            # We use "cxcsec" because of the following features:
            #
            # 1. It's one of the astropy.time.Time formats that
            #    measures time in seconds (alongside with "unix"
            #    and "gps")
            #
            # 2. Of the three choices, "cxcsec" uses the most
            #    recent date as reference (1998-01-01, vs.
            #    1990-01-01 for "gps" and 1980-01-06 for "unix").
            t0 = self.start_time_process.cxcsec
        else:
            t0 = self.start_time_process

        return t0 + np.arange(self.n_samples_process) / self.sampling_rate_hz

    def set_hwp(self, hwp):
        if isinstance(hwp, IdealHWP):
            self.mueller_hwp = np.array(
                [np.diag([1.0, 1.0, -1.0, -1.0]) for _ in self.mueller_hwp]
            )

        elif isinstance(hwp, NonIdealHWP):
            if hwp.calculus is HWPFormalism.JONES:
                assert all(d is not None for d in self.jones_hwp), (
                    "Jones formalism was selected but at least one detector does not have jones_hwp attribute."
                )
                if hwp.harmonic_expansion:
                    assert all(len(d) >= 2 for d in self.jones_hwp), (
                        "harmonic_expansion is set to True but at least one detector has less then 2 jones matrices."
                    )

            elif hwp.calculus is HWPFormalism.MUELLER:
                assert all(d is not None for d in self.mueller_hwp), (
                    "Mueller formalism was selected but at least one detector does not have mueller_hwp attribute."
                )
                if hwp.harmonic_expansion:
                    assert all(len(d) >= 3 for d in self.mueller_hwp), (
                        "harmonic_expansion is set to True but at least one detector has less then 3 mueller matrices."
                    )
                else:
                    assert all(np.shape(d) == (4, 4) for d in self.mueller_hwp), (
                        "harmonic_expansion is set to False but the mueller_hwp of at least one detector is not a 4x4 matrix."
                    )

        self.hwp = hwp

    def prepare_pointings(
        self,
        instrument: InstrumentInfo,
        spin2ecliptic_quats: RotQuaternion,
        hwp: HWP | None = None,
        maximum_internal_buffer_mem_mb: float = DEFAULT_INTERNAL_BUFFER_SIZE_FOR_POINTINGS_MB,
    ) -> None:
        """Prepare quaternion-based pointing and HWP information for this observation.

        This method initializes the :class:`.PointingProvider` used to compute
        time-dependent detector pointing angles (θ, φ, ψ) and, optionally, HWP angles.
        It combines the global spin-to-Ecliptic quaternions with the instrument’s
        internal boresight-to-spin rotation to produce a final boresight-to-Ecliptic
        quaternion, which is stored internally.

        If a Half-Wave Plate (HWP) model is provided, it is attached to the pointing
        provider and its Mueller matrix is applied to all detectors that do not already
        have one assigned. If no HWP is passed, all detectors must already define their
        own Mueller matrices.

        Args:
            instrument (InstrumentInfo):
                The instrument definition containing the boresight-to-spin rotation.

            spin2ecliptic_quats (RotQuaternion):
                Time-dependent rotation from the spin frame to the Ecliptic frame.
                Typically generated using :meth:`.ScanningStrategy.generate_spin2ecl_quaternions`.

            hwp (HWP | None):
                Optional HWP model. If provided, it is stored and its Mueller matrix
                applied to all detectors lacking one.

            maximum_internal_buffer_mem_mb (float):
                Maximum number of megabytes (MB) to allocate for internal buffers during
                the computation of pointings. Set to -1 to remove any limit.

        Raises:
            AssertionError:
                If `hwp` is not provided and one or more detectors do not have a
                pre-assigned Mueller matrix.

        Notes:
            After calling this method, the observation becomes ready to compute pointings
            via :meth:`.get_pointings()` or :meth:`.get_hwp_angle()` using its
            internal :class:`.PointingProvider`.
        """

        self._set_pointing_provider(
            bore2ecliptic_quats=spin2ecliptic_quats * instrument.bore2spin_quat,
            hwp=hwp,
            maximum_internal_buffer_mem_mb=maximum_internal_buffer_mem_mb,
        )

    def _set_pointing_provider(
        self,
        bore2ecliptic_quats: RotQuaternion,
        hwp: HWP | None = None,
        maximum_internal_buffer_mem_mb: float = DEFAULT_INTERNAL_BUFFER_SIZE_FOR_POINTINGS_MB,
    ) -> None:
        """Build the :class:`.PointingProvider` from the boresight-to-Ecliptic quaternions

        The quaternions are used as they are, without copying them: several
        observations can thus share the same :class:`.RotQuaternion` object.
        """

        assert (maximum_internal_buffer_mem_mb > 0) or (
            maximum_internal_buffer_mem_mb == -1
        ), (
            "Invalid value for maximum_internal_buffer_mem_mb ({val}), it must either be -1 or a positive number".format(
                val=maximum_internal_buffer_mem_mb
            )
        )

        pointing_provider = PointingProvider(
            bore2ecliptic_quats=bore2ecliptic_quats,
            hwp=hwp,
            maximum_internal_buffer_mem_mb=maximum_internal_buffer_mem_mb,
        )

        self.pointing_provider = pointing_provider

        # If the hwp object is passed and is not initialised in the observations, it gets applied to all detectors
        if hwp is None:
            assert self.no_mueller_hwp() or self.no_jones_hwp(), (
                "Some detectors have been initialized with a mueller_hwp or jones_hwp,"
                "but no HWP object has been passed to prepare_pointings."
            )
            self.has_hwp = False
        else:
            self.hwp = hwp
            self.has_hwp = True

    def get_pointings(
        self,
        detector_idx: int | list[int] | str = "all",
        pointing_buffer: npt.NDArray | None = None,
        hwp_buffer: npt.NDArray | None = None,
        pointings_dtype=np.float64,
        nside_centering: int | None = None,
        nthreads: int | None = None,
        compute_hwp_angle: bool = True,
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Ecliptic,
    ) -> tuple[npt.NDArray, npt.NDArray | None]:
        """Compute the pointings for one or more detectors in this observation

        This method triggers the computation of the matrix of pointings that indicate
        the direction of the line of sight for each sample in the TOD of the current
        :class:`.Observation` instance. You must call either
        :func:`.prepare_pointings` or :meth:`.Simulation.prepare_pointings`
        *before* invoking this method.

        The parameter `detector_idx` specifies which detectors should be included in
        the computation. Use ``"all"`` to ask for the pointings of *all* the detectors
        in this Observation; if you just want a subset of them, pass a list with their
        zero-based index; if you just want the pointings for one detector, you can
        pass an integer. The following calls are all legitimate::

            # All the detectors are included
            pointings, hwp_angle = cur_obs.get_pointings("all")
            # This returns ``(N_det, N_samples, 3)`` array

            # Only the first two detectors are included
            pointings, hwp_angle = cur_obs.get_pointings([0, 1])
            # This returns ``(2, N_samples, 3)`` array

            # Only the first detector is used
            pointings, hwp_angle = cur_obs.get_pointings(0)
            # This returns ``(N_samples, 3)`` array

            # NB if a list of indices is passed an array of dimension ``(N_det, N_samples, 3)``
            # is always returned
            # For example this
            pointings, hwp_angle = cur_obs.get_pointings([0])
            # returns ``(1, N_samples, 3)`` array

        The return value is a pair containing (1) the pointing matrix and (2) the
        HWP angle. The pointing matrix is a NumPy array with shape ``(N_det, N_samples, 3)``,
        where ``N_det` is the number of detectors and ``N_samples`` is the number of
        samples in the TOD (the field ``Observation.n_samples_process``). The last dimension
        spans the three angles θ (colatitude, in radians), φ (longitude, in radians),
        and ψ (orientation angle, in radians). *Important*: if you ask for just *one*
        detector passing the index of the detector, the shape of the pointing matrix
        will always be ``(N_samples, 3)``.
        The pointings can be aligned to the center of the HEALPix pixel setting
        nside_centering to the nside of an HEALPix map.
        The HWP angle is always a vector with shape ``(N_samples,)``, as it does
        not depend on the list of detectors.
        As it does not depend on the detectors, you can pass
        ``compute_hwp_angle=False`` to skip its computation when you already have
        it (e.g., in a loop over the detectors); in this case, the HWP angle
        returned is ``None``.

        The pointings are in Ecliptic coordinates, unless you pass
        ``output_coordinate_system=CoordinateSystem.Galactic``: in this case
        they are computed rotating the quaternions, which is faster than
        rotating the angles afterwards with :func:`.rotate_coordinates_e2g`.

        The return value is allocated internally by the method. If you instead want to
        pass a pre-allocated structure, you can use the `pointing_buffer` and
        `hwp_buffer` parameters. In this case, the return value will be *always*
        equal to ``(pointing_buffer, hwp_buffer)``.
        """
        assert self.pointing_provider is not None, (
            "You must initialize pointing_provider; use Simulation.prepare_pointings()"
        )

        # Simplest case: we need just one detector
        if isinstance(detector_idx, int):
            assert (detector_idx >= 0) and (detector_idx < self.n_detectors), (
                f"Invalid detector index {detector_idx}, it must be a number between 0 and {self.n_detectors - 1}"
            )
            assert self.quat is not None, (
                "Detector quaternions have not been initialized."
            )

            pointing_buffer, hwp_buffer = self.pointing_provider.get_pointings(
                detector_quat=self.quat[detector_idx],
                start_time=self.start_time_process,
                start_time_simulation=self.start_time_simulation,
                sampling_rate_hz=self.sampling_rate_hz,
                nsamples=self.n_samples_process,
                pointing_buffer=pointing_buffer,
                hwp_buffer=hwp_buffer,
                pointings_dtype=pointings_dtype,
                compute_hwp_angle=compute_hwp_angle,
                output_coordinate_system=output_coordinate_system,
            )
            _center_pointings(pointing_buffer, nside_centering, nthreads)
            return pointing_buffer, hwp_buffer

        # More complex case: we need all the detectors
        if isinstance(detector_idx, str):
            assert detector_idx == "all", f"Unknown set of detectors: '{detector_idx}'"

            # Recursive call
            return self.get_pointings(
                list(range(self.n_detectors)),
                pointing_buffer=pointing_buffer,
                hwp_buffer=hwp_buffer,
                pointings_dtype=pointings_dtype,
                nside_centering=nside_centering,
                compute_hwp_angle=compute_hwp_angle,
                output_coordinate_system=output_coordinate_system,
                nthreads=nthreads,
            )

        # Most complex case: an explicit list (or NumPy array) of detectors
        assert np.ndim(detector_idx) != 0

        expected_shape = (len(detector_idx), self.n_samples_process, 3)
        if pointing_buffer is not None:
            assert pointing_buffer.shape == expected_shape, (
                "pointing_buffer has a wrong shape, it is {actual} but should be {expected}".format(
                    actual=pointing_buffer.shape, expected=expected_shape
                )
            )
        else:
            pointing_buffer = np.empty(expected_shape, dtype=pointings_dtype)

        expected_shape = (self.n_samples_process,)
        if self.pointing_provider.has_hwp() and compute_hwp_angle:
            if hwp_buffer is not None:
                assert hwp_buffer.shape == expected_shape, (
                    "hwp_buffer has a wrong shape, it is {actual} but should be {expected}".format(
                        actual=hwp_buffer.shape, expected=expected_shape
                    )
                )
            else:
                hwp_buffer = np.empty(expected_shape, dtype=pointings_dtype)
        else:
            hwp_buffer = None

        # For a generic case with *four* detectors, we need *two* iterators.
        # Consider the detectors
        #
        #      det#0    det#1    det#2    det#3
        #
        # Suppose that we're asking for the pointings of
        # detectors #1 and #3. In this case, the pointing matrix will be such that
        #
        #    pointings[0, :, :] ← pointings of det#1
        #    pointings[1, :, :] ← pointings of det#3
        #
        # Thus, index 0 in the `pointings` matrix maps to index 1 in the list of
        # detectors, and index 1 maps to index 3. The `rel_det_idx` index
        # is used with the `pointings` matrix, while `abs_det_idx` is used
        # with the list of detectors.
        for rel_det_idx, abs_det_idx in enumerate(detector_idx):
            _ = self.get_pointings(
                abs_det_idx,
                pointing_buffer=pointing_buffer[rel_det_idx, :, :],
                hwp_buffer=hwp_buffer,
                # The HWP angle is the same for all the detectors
                compute_hwp_angle=(hwp_buffer is not None) and (rel_det_idx == 0),
                output_coordinate_system=output_coordinate_system,
                nthreads=nthreads,
            )

        _center_pointings(pointing_buffer, nside_centering, nthreads)

        return pointing_buffer, hwp_buffer

    def get_hwp_angle(
        self,
        hwp_buffer: npt.NDArray | None = None,
        pointings_dtype=np.float64,
    ) -> npt.NDArray | None:
        """Compute the Half-Wave Plate (HWP) angle for this observation.

        This method triggers the time-domain computation of the HWP angle using the
        internally stored :class:`.PointingProvider`. It returns a NumPy array of shape
        `(n_samples,)` containing the HWP angle in radians for the entire duration
        of the observation.

        If the observation does not include a Half-Wave Plate, the method returns `None`.

        Args:
            hwp_buffer (np.ndarray, optional):
                Optional pre-allocated array of shape `(n_samples,)` in which to store the
                HWP angle values. If not provided, a new buffer will be allocated.

            pointings_dtype (data-type, optional):
                Data type to use when allocating the HWP buffer, if needed.
                Defaults to `np.float64`.

        Returns:
            np.ndarray or None:
                The array containing the computed HWP angles (in radians),
                or `None` if no HWP is configured for the observation.

        Raises:
            AssertionError:
                If the `pointing_provider` has not been initialized (e.g., `prepare_pointings()`
                has not been called), or if the provided `hwp_buffer` does not match the
                expected shape.

        Example:
            hwp_angle = obs.get_hwp_angle()
            hwp_angle.shape -> (obs.n_samples_process,)
        """
        assert self.pointing_provider is not None, (
            "You must initialize pointing_provider; use Simulation.prepare_pointings()"
        )

        expected_shape = (self.n_samples_process,)
        if self.pointing_provider.has_hwp():
            if hwp_buffer is not None:
                assert hwp_buffer.shape == expected_shape, (
                    "hwp_buffer has a wrong shape, it is {actual} but should be {expected}".format(
                        actual=hwp_buffer.shape, expected=expected_shape
                    )
                )
            else:
                hwp_buffer = np.empty(expected_shape, dtype=pointings_dtype)

            self.pointing_provider.get_hwp_angle(
                start_time=self.start_time_process,
                start_time_simulation=self.start_time_simulation,
                sampling_rate_hz=self.sampling_rate_hz,
                nsamples=self.n_samples_process,
                hwp_buffer=hwp_buffer,
                pointings_dtype=pointings_dtype,
            )
            self.has_hwp = True
        else:
            hwp_buffer = None

        return hwp_buffer

    def precompute_pointings(
        self,
        pointings_dtype=np.float64,
    ) -> None:
        """Precompute and store the full pointing matrix and HWP angles for this observation.

        This method computes the time-domain pointing angles (θ, φ, ψ) and, if applicable,
        HWP angles for all detectors in the current observation. The results are stored
        in the fields `self.pointing_matrix` and `self.hwp_angle`.

        This is typically used to cache the pointings when running in a mode that avoids
        on-the-fly computation.

        Args:
            pointings_dtype (data-type, optional):
                Data type to use for the computed arrays. Defaults to `np.float64`.

        Raises:
            AssertionError:
                If `prepare_pointings()` has not been called prior to this method,
                i.e., if `self.pointing_provider` is not defined.

        Notes:
            This method must be called after `prepare_pointings()`.
        """
        assert "pointing_provider" in dir(self), (
            "you must call prepare_pointings() on a set of observations "
            "before calling precompute_pointings()"
        )

        pointing_matrix, hwp_angle = self.get_pointings(
            detector_idx="all", pointings_dtype=pointings_dtype
        )
        self.pointing_matrix = pointing_matrix
        self.hwp_angle = hwp_angle

    def no_mueller_hwp(self) -> bool:
        "Return True if no detectors have defined a Mueller matrix for the HWP"
        return (self.mueller_hwp is None) or all(m is None for m in self.mueller_hwp)

    def no_jones_hwp(self) -> bool:
        "Return True if no detectors have defined a Jones matrix for the HWP"
        return (self.jones_hwp is None) or all(m is None for m in self.jones_hwp)

    def _set_mpi_subcommunicators(self):
        """
        This function splits the global MPI communicator into two kinds of
        sub-communicators:

        1. A sub-communicator for each block of detectors, that contains all the
        processes corresponding to that detector block. This sub-communicator
        is an attribute of the :class:`.Observation` class.

        2. A sub-communicator for each block of time that contains all the processes
        corresponding to that time block.  This sub-communicator
        is an attribute of the :class:`.Observation` class.
        """

        # Set the detector and time block sub-communicators to
        # `_SerialMpiCommunicator()` when MPI is not being used
        self.comm_det_block = _SerialMpiCommunicator()
        self.comm_time_block = _SerialMpiCommunicator()

        if hasattr(self.comm, "Split"):
            det_color = self.comm.rank // self.n_blocks_time
            time_color = self.comm.rank % self.n_blocks_time
            self.comm_det_block = self.comm.Split(det_color)
            self.comm_time_block = self.comm.Split(time_color)

    def get_hitmap(
        self,
        nside: int,
        detector_idx: int | list[int] | str = "all",
        output_coordinate_system: CoordinateSystem = CoordinateSystem.Galactic,
        nest: bool = False,
        nthreads: int | None = None,
    ) -> npt.NDArray:
        """Build a Healpix hit-count map for the observation.

        This method uses the pointings to obtain a map containing the number of
        samples falling in each pixel. The pointings are computed one detector at a
        time, so the memory needed is that of a single detector.

        Args:
            nside (int):
                Resolution of the returned Healpix map.
            detector_idx (int, list[int] or str):
                Same as in :meth:`.get_pointings`: specifies which detectors should be
                included in the computation. Use ``"all"`` to include *all* the
                detectors in this Observation; if you just want a subset of them, pass
                a list with their zero-based index, or an integer for one detector.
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

        Raises:
            AssertionError:
                If `prepare_pointings()` has not been called.

        """

        assert self.pointing_provider is not None, (
            "You must initialize pointings; use Simulation.prepare_pointings()"
        )

        if isinstance(detector_idx, str):
            assert detector_idx == "all", f"Invalid detector_idx {detector_idx!r}"
            det_indices = range(self.n_detectors)
        elif isinstance(detector_idx, int):
            det_indices = [detector_idx]
        else:
            det_indices = detector_idx

        hpx = Healpix_Base(nside, "RING" if not nest else "NEST")
        nthreads = resolve_nthreads(nthreads)
        hitmap = np.zeros(hpx.npix(), dtype=np.int64)
        for det_idx in det_indices:
            pointings, _ = self.get_pointings(
                det_idx,
                compute_hwp_angle=False,
                output_coordinate_system=output_coordinate_system,
            )
            pixels = hpx.ang2pix(pointings[:, 0:2], nthreads=nthreads)
            hitmap += np.bincount(pixels, minlength=hitmap.size)

        return hitmap
