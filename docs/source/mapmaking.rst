.. _mapmaking:

Map-making
==========

.. contents:: Table of Contents
   :depth: 2
   :local:

The primary aim of the LiteBIRD Simulation Framework is to create
synthetic timestreams as if the real LiteBIRD acquired them.
The process of creating maps out of these timelines is
called *map-making* and it is strictly considered a data-analysis
task, not a simulation task. However, since most of the assessments on
the quality of a timestream can only be done on maps, the LiteBIRD
Simulation Framework provides some facilities to produce maps out of
timestreams. These maps are created using the `Healpix
<https://en.wikipedia.org/wiki/HEALPix>`_ pixelization scheme and
saved in FITS files.

The framework provides the following solutions:

1. A *binner*, i.e., a simple map-maker that assumes that only
   uncorrelated noise is present in the timelines.

2. A *pair-differencing* map-maker that solves for Q/U only by
   differencing T/B detector pairs on the same wafer pixel.

3. A *destriper*, i.e., a more advanced map-maker that can remove the
   effect of correlated instrumental noise from the timelines before
   producing a map. We usually refer to correlated noise as 1/f
   noise, and the purpose of the destriper is to estimate its
   contribution and remove it from the timelines; then, a classical
   *binner* is run over the cleaned timelines.

4. You can also use :func:`.save_simulation_for_madam` to save TODs
   and pointing information to disk and then manually call the `Madam
   map-maker <https://arxiv.org/abs/astro-ph/0412517>`_.

5. An interface to use the
   `BrahMap <https://github.com/anand-avinash/BrahMap>` GLS mapmaker.
   (To use this, you must ensure that the package is installed, thus
   see `BrahMap documentation <https://anand-avinash.github.io/BrahMap/>`.)

6. An interface to the `pysanepic <https://github.com/litebird/pysanepic>`_
   GLS mapmaker, which models 1/f noise (requires the package ``pysanepic``).

In this chapter, we assume you have already created the timelines
to be used as input to the destriper. Here is a sample code
that creates a simple timeline containing white noise for two
detectors::

    import numpy as np
    import astropy.units as u
    from numpy.random import MT19937, RandomState, SeedSequence

    import litebird_sim as lbs

    sim = lbs.Simulation(
        base_path="destriper_output",
        start_time=0,
        duration_s=86400.0,
        random_seed=12345,
    )

    sim.set_scanning_strategy(
        scanning_strategy=lbs.SpinningScanningStrategy(
            spin_sun_angle_rad=np.deg2rad(30),  # CORE-specific parameter
            spin_rate_hz=0.5 / 60,  # Ditto
            # We use astropy to convert the period (4 days) in
            # seconds
            precession_rate_hz=1.0 / (4 * u.day).to("s").value,
        )
    )
    instr = lbs.InstrumentInfo(
        name="core",
        spin_boresight_angle_rad=np.deg2rad(65),
    )

    # We create two detectors, whose polarization angles are separated by π/2
    sim.create_observations(
        detectors=[
            lbs.DetectorInfo(name="0A", sampling_rate_hz=10),
            lbs.DetectorInfo(
                name="0B", sampling_rate_hz=10, quat=lbs.quat_rotation_z(np.pi / 2)
            ),
        ],
        tod_dtype=np.float64,
        n_blocks_time=lbs.MPI_COMM_WORLD.size,
        split_list_over_processes=False,
    )

    # Generate some white noise
    rs = RandomState(MT19937(SeedSequence(123456789)))
    for curobs in sim.observations:
        curobs.tod *= 0.0
        curobs.tod += rs.randn(*curobs.tod.shape)


The paper :cite:`2009:kurkisuonio:destriping` explains
the theory of binners and destripers. Our implementation
closely follows the terminology used in the paper. In
this chapter, we will refer to the paper as KS2009.


.. _mapmaking-binner:

Binner
------

Once you have generated a set of observations, either on a single
process or distributed over several mpi processes, you can create a
simple binned map with the function :func:`.make_binned_map`. This function
takes one or more :class:`.Observation` objects and the Healpix
resolution of the output map (``nside``), and it produces a coadded map.
The algorithm assumes white noise and each detector gets weighted by
:math:`1 / \text{NET}^2`. If the pointing information is not provided in the
observation, it can be passed through the optional argument `pointings`,
with a syntax similar to :func:`.scan_map_in_observations`.
The output map is in Galactic coordinates, but you can specify the
coordinate system you want via the parameter `output_coordinates`.
This is how it should be called::

    result = lbs.make_binned_map(nside=128, observations=observations)
    healpy.mollview(result.binned_map[0])

The function obtains pointing information from the :class:`.Observation`
(either using the precomputed pointing or computed on the fly). As an
alternative, you can provide pointings as a list of numpy arrays.
The result is an instance of the class :class:`.BinnerResult`
and contains both the I/Q/U maps and the covariance matrix.

Function :func:`.make_binned_map` has a high-level interface in the class
:class:`.Simulation` that bins the content of the observations into maps.
The syntax is identical to :func:`.make_binned_map`::

    result = sim.make_binned_map(nside=nside)
    healpy.mollview(result.binned_map[0])


The :class:`.BinnerResult` class contains the field ``binned_map``,
which is a Healpix map containing the binned values of the samples.

Using a simple example, we now explain how the function calculates
the binned map. Suppose we measured just two pixels in the map with
only seven measurements. (These numbers are ridiculous, but in this
way, the matrices we will write will be more manageable!)

Each sample is associated with a direction in the sky (the *pointing
information*), but from the point of view of the binner, the only
quantity that matters is the pixel index in the map associated with
the pointing direction. In our example, the seven samples will measure
just two pixels in the sky with different attack (polarization) angles.
The following figure and table show how the seven TOD samples observe
the two pixels. The bars refer to the polarization angle of the detector.

.. |pixel1| image:: images/destriper-pixel1.svg

.. |pixel2| image:: images/destriper-pixel2.svg

.. _todsamples-in-mapmaking-figure:
.. figure:: images/destriper-tod-angles.svg

   Toy-example of a TOD containing 7 samples.

   The figure shows how the seven samples observe each of the two pixels
   in the map. The thick bars represent the direction of the attack angle
   ψ, which coincides with the polarization angle of the detector projected
   on the center of the pixel.


.. _todsamples-in-mapmaking-table:
.. list-table:: Samples in the TOD, their polarization angle ψ, and the pixel they hit
   :header-rows: 1

   * - #
     - ψ
     - Pixel
   * - 1
     - 90°
     - |pixel1| (1)
   * - 2
     - 30°
     - |pixel1| (1)
   * - 3
     - 90°
     - |pixel2| (2)
   * - 4
     - 15°
     - |pixel2| (2)
   * - 5
     - 30°
     - |pixel2| (2)
   * - 6
     - 45°
     - |pixel2| (2)
   * - 7
     - 60°
     - |pixel1| (1)

A fundamental quantity in KS2009 is the *pointing matrix* matrix
:math:`P`: it is a :math:`(N_t, 3N_p)` matrix where :math:`N_t`
is the number of samples in the TOD (7 in our case) and
:math:`N_p` is the number of pixels observed by the TOD (2 in
our case). Thus, for our simple example :math:`P` is

.. math::

    P = \begin{pmatrix}
    \textcolor{#002683}{1}& \textcolor{#002683}{\cos90^\circ}& \textcolor{#002683}{\sin90^\circ}& 0& 0& 0\\
    \textcolor{#002683}{1}& \textcolor{#002683}{\cos30^\circ}& \textcolor{#002683}{\sin30^\circ}& 0& 0& 0\\
    0& 0& 0& \textcolor{#268300}{1}& \textcolor{#268300}{\cos90^\circ}& \textcolor{#268300}{\sin90^\circ}\\
    0& 0& 0& \textcolor{#268300}{1}& \textcolor{#268300}{\cos15^\circ}& \textcolor{#268300}{\sin15^\circ}\\
    0& 0& 0& \textcolor{#268300}{1}& \textcolor{#268300}{\cos30^\circ}& \textcolor{#268300}{\sin30^\circ}\\
    0& 0& 0& \textcolor{#268300}{1}& \textcolor{#268300}{\cos45^\circ}& \textcolor{#268300}{\sin45^\circ}\\
    \textcolor{#002683}{1}& \textcolor{#002683}{\cos60^\circ}& \textcolor{#002683}{\sin60^\circ}& 0& 0& 0
    \end{pmatrix},

where the number of rows matches the number of samples in the TOD (7), and
for each pixel there are three columns corresponding to I, Q, and U.

Enough samples must cover each pixel: there must be at least three
non-degenerate polarization angles to recover the three Stokes
parameters associated with it (I, Q, and U). KS2009 describes
how to compute them through the matrix
:math:`M = P^T\cdot C_w^{-1}\cdot P`, where :math:`C_w` is a diagonal
matrix with shape :math:`(N_t, N_t)`, where each element along the diagonal
is :math:`\sigma^2`, the white-noise variance of the sample:

.. math::

   C_w = \begin{pmatrix}
   \sigma^2& 0& 0& 0& 0& 0& 0\\
   0& \sigma^2& 0& 0& 0& 0& 0\\
   0& 0& \sigma^2& 0& 0& 0& 0\\
   0& 0& 0& \sigma^2& 0& 0& 0\\
   0& 0& 0& 0& \sigma^2& 0& 0\\
   0& 0& 0& 0& 0& \sigma^2& 0\\
   0& 0& 0& 0& 0& 0& \sigma^2
   \end{pmatrix}

The square matrix :math:`M = P^T\cdot C_w^{-1}\cdot P` has shape
:math:`(3 N_p, 3 N_p)`: each pixel in the map is associated to a
3×3 block along the diagonal:

.. math::

    M = \begin{pmatrix}
    \textcolor{#002683}{\frac3{\sigma^2}}&
        \textcolor{#002683}{-\frac1{\sigma^2}}&
        \textcolor{#002683}{\frac{\sqrt3}{\sigma^2}}&
        0& 0& 0\\
    \textcolor{#002683}{-\frac1{\sigma^2}}&
        \textcolor{#002683}{\frac3{2\sigma^2}}&
        \textcolor{#002683}{0}&
        0& 0& 0\\
    \textcolor{#002683}{\frac{\sqrt3}{\sigma^2}}&
        \textcolor{#002683}{0}&
        \textcolor{#002683}{\frac{3}{2\sigma^2}}&
        0& 0& 0\\
    0& 0& 0&
        \textcolor{#268300}{\frac4{\sigma^2}}&
        \textcolor{#268300}{\frac{\sqrt3 - 1}{2\sigma^2}}&
        \textcolor{#268300}{\frac{\sqrt3 + 3}{2\sigma^2}}\\
    0& 0& 0&
        \textcolor{#268300}{\frac{\sqrt3 - 1}{2\sigma^2}}&
        \textcolor{#268300}{\frac2{\sigma^2}}&
        \textcolor{#268300}{\frac{\sqrt3}{2\sigma^2}}\\
    0& 0& 0&
        \textcolor{#268300}{\frac{\sqrt3 + 3}{2\sigma^2}}&
        \textcolor{#268300}{\frac{\sqrt 3}{2\sigma^2}}&
        \textcolor{#268300}{\frac2{\sigma^2}}
    \end{pmatrix}

If we assigned different values for :math:`\sigma` to the
seven elements along the diagonal of :math:`C_w`, then
the 3×3 subblocks of the :math:`M` matrix would have changed
to reflect the fact that those samples with smaller
:math:`\sigma` have a greater weight in determining the
value of the Stokes parameter.

Once we have the matrices :math:`P`, :math:`C_w`, and :math:`M`,
determining the value of the three Stokes parameters I, Q, U for
each pixel is trivial. The signal :math:`s` measured by a detector
is a function of :math:`I`, :math:`Q`, :math:`U`, the
polarization angle :math:`\psi`, and the polarization efficiency
:math:`\gamma` of the detector (the field ``pol_efficiency`` of
:class:`.DetectorInfo`):

.. math::

   s = I + \gamma\,(Q \cos2\psi + U\sin2\psi)

and thus we can exploit the redundancy of the measurements per
each pixel (remember: at least three measurements per pixel with
non-degenerate angles!) by running a simple :math:`\chi^2` minimization
assuming Gaussian noise. The result is the following:

.. math::

   m = M^{-1}\cdot P^T\cdot C_w^{-1}\cdot y,

where :math:`y` is a 7-element vector containing the TOD samples
:math:`s_i` and :math:`m` is a 6-element vector containing the
estimates of the Stokes parameters I, Q, and U for the two pixels
in the map according to the following order:

.. math::

   m = \begin{pmatrix}I_1& Q_1& U_1& I_2& Q_2& U_2\end{pmatrix}

The presence of the matrix :math:`C_w^{-1}` scales
the value of each sample so that the ones affected by larger noise
will be made smaller; the :math:`P^T` factor sums all the samples
in the TOD that fall within the same pixel, and finally :math:`M^{-1}`
“solves” the linear system for the three parameters I, Q, and U per
each pixel.

Once the call to :func:`.make_binned_map` ends, the field ``invnpp``
of the :class:`.BinnerResult` object returned by the function
contains an array with shape :math:`(N_p, 3, 3)`, where each
3×3 block is the inverse of the sub-matrix :math:`M_i` for the
*i*-th pixel, i.e., the noise covariance of I, Q, U in that pixel, in
the units of the TOD squared.

.. note::

   Despite the name, which comes from Madam, ``invnpp`` (and the
   columns written with ``include_inv_covariance``) is the covariance
   :math:`M_i^{-1}`, not its inverse :math:`M_i`. It includes only the
   correlations among I, Q, U within each pixel, not those between
   pixels.


Data splits
^^^^^^^^^^^


The function :func:`.make_binned_map` is also able to provide data
splits both in time and in detector space. The time split is passed
through a string in the parameter `time_split`; the same applies for
`detector_split`. Currently, the supported time splits are:

- ``"full"`` (default): no split.
- ``"first_half"``: use the first half of the TOD.
- ``"second_half"``: use the second half of the TOD.
- ``"odd"``: use the odd samples of the TOD.
- ``"even"``: use the even samples of the TOD.
- ``"yearX"``: use the TOD samples relative to the X-th year of observation.
  The X-th part must be an integer between 1 and 3.
- ``"surveyX"``: assuming that a complete survey is performed in 6 months,
  use the X-th survey. X must be an integer between 1 and 6.

There are three supported options for the detector split:

- ``"full"`` (default): no split is performed.
- ``"waferXXX"``: use the detectors in the wafer XXX. The XXX part
  must specify the wafer (e.g. "L00", "M01", or "H02").

The final data split will correspond to the combination of the two splits.

The function :func:`.check_valid_splits` will check whether the requested
split is part of the list above. If the split is not valid, the function
will raise a ``ValueError``. In addition, it will check whether the requested
split is compatible with the observation duration and the detector
list. Thus, for example, if the observation lasts one year, the split ``year2``
will raise an ``AssertionError``. Similarly, if some detector in the L00 wafer
does the observation, ``waferL03`` will also raise an ``AssertionError``.
The map-makers run the same checks every time they build the masks of the
splits, also when they are called directly instead of through
:class:`.Simulation`. The splits for ``yearX`` and ``surveyX`` require the
observation to last at least X years or X half-years.


.. _mapmaking-flags:

Flags
^^^^^

The parameter `flags` of :func:`.make_binned_map` lists the attributes of
the :class:`.Observation` objects holding the flags (see
:ref:`observations`), either per detector, like ``"local_flags"``, or
common to all the detectors, like ``"global_flags"``. Flagged samples are
excluded from the map, together with those outside the time split. By
default, any nonzero flag excludes a sample; with `flag_mask`, only the
bits it contains do::

    # Exclude only the samples near planets
    result = lbs.make_binned_map(
        nside=nside,
        observations=sim.observations,
        flags=["local_flags", "global_flags"],
        flag_mask=lbs.FLAG_PLANET,
    )

Flags that have never been written (``None``) mean that all the samples
are good. By default, `flags` is ``None`` and no sample is excluded.


.. _mapmaking-pair-differencing:

Pair Differencing (Q/U only)
----------------------------

The function :func:`.make_pair_differenced_map` implements QU map-making
from detector pairs. For each pair of detectors in the same wafer pixel,
the map-maker differences the timelines (T - B) and solves a 2x2 system
for Q and U in each sky pixel.

If :math:`\psi_T` and :math:`\psi_B` are the effective polarization angles
and :math:`\gamma_T` and :math:`\gamma_B` the polarization efficiencies
of the two detectors in the pair, the model used in map-making is

.. math::

   d_T - d_B = Q\,[\gamma_T\cos(2\psi_T) - \gamma_B\cos(2\psi_B)] + U\,[\gamma_T\sin(2\psi_T) - \gamma_B\sin(2\psi_B)].

The detector weights returned by ``get_map_making_weights`` are
sample noise variances, :math:`w_i = \sigma_i^2 = f_{\mathrm{samp}}\,\mathrm{NET}_i^2`.
For independent detector noise, the variance of the differenced timeline is
the sum of the detector variances:

.. math::

   w_{\mathrm{pair}} = \sigma_T^2 + \sigma_B^2 = w_T + w_B.

The normal matrix and right-hand side use :math:`1/w_{\mathrm{pair}}`.

The parameters `flags` and `flag_mask` work as in :func:`.make_binned_map`
(see :ref:`mapmaking-flags`): a sample enters the difference of a pair only
if it is flagged in neither detector.

This is the low-level usage::

  result = lbs.make_pair_differenced_map(nside=128, observations=observations)
  healpy.mollview(result.binned_map[0])  # Q
  healpy.mollview(result.binned_map[1])  # U

The :class:`.PairDifferencingResult` output contains:

- ``binned_map`` with shape ``(2, N_pix)`` (Q/U only),
- ``invnpp`` with shape ``(N_pix, 2, 2)``: the noise covariance of Q and
  U in each pixel (like the ``invnpp`` of the binner, it is a covariance,
  not its inverse).

The corresponding high-level interface is :meth:`Simulation.make_pair_differenced_map`::

  result = sim.make_pair_differenced_map(nside=nside)

Constraints for this map-maker:

- each local observation must provide detector attributes ``pol``, ``wafer``, and ``pixel``;
- detectors must form valid T/B pairs within each ``(wafer, pixel)`` group;
- paired detectors must point to the same sky pixel for the selected samples.

Time and detector splits are supported with the same semantics of :func:`.make_binned_map`.

.. _mapmaking-destriper:

Destriper
---------

If you know that your simulation contains 1/f noise, you should avoid using
the binner and instead employ a better map-making algorithm. With 1/f noise,
the hypothesis that the noise be white drops and the binning equation is no
longer valid.

The destriping algorithm is implemented by the :func:`.make_destriped_map`,
functionally equivalent to :func:`.make_binned_map`. However, as
the algorithm it implements is more complex, you must provide more
information when calling it. Specifically, you should instantiate an
instance of the class :class:`.DestriperParameters`::

    params = DestriperParameters(
        ...
    )

    result = lbs.make_destriped_map(
        nside=nside,
        observations=observations,
        params=params,
    )
    healpy.mollview(result.destriped_map)

Pointing information is handled identically to :func:`.make_binned_map`.
The result is an instance of the class :class:`.DestriperResult`, which
is similar to :class:`.BinnerResult` but it contains much more information.

Function :func:`.make_destriped_map` has a high level interface in the class
:class:`.Simulation` that applies the destriper algorithm to all the
observations in the simulation.
The syntax is identical to :func:`.make_destriped_map`::

    result = sim.make_destriped_map(nside=nside)
    healpy.mollview(result.destriped_map)

We will now explain how a destriper works and what the meaning of each
parameter in the classes :class:`.DestriperParameters` and
:class:`.DestriperResult` is. Apart from KS2009, another source of information
is the file
`test/test_destriper.py <https://github.com/litebird/litebird_sim/blob/master/test/test_destriper.py>`_:
it compares the results of the destriper with the analytical solution of the
simple 7-sample model we discuss here.

The idea of a destriper is to group consecutive samples in the same TOD into
different *baselines*. Each baseline must contain a number of samples such that
the noise within it will be roughly white; thus, the baseline should not contain
too many samples! A good rule of thumb is to make the time span covered by
one baseline shorter than the inverse of the knee frequency for that detector.
The destriper works by assuming that the effect of 1/f noise on all the samples
within the baselines is a purely additive factor; this is an approximation,
but for experiments like Planck, it has worked well.

.. figure:: images/destriper-baselines.svg

   Baselines in a destriper

   A destriper seeing the 13 samples in the figure could decide to group them
   into two baselines: 7 within the first baseline, and 6 within the second
   baseline. The level :math:`a_i` of each baseline is represented by a dashed
   horizontal line.

The purpose of the destriper is to model 1/f noise using the baselines and produce
a cleaned map. It does so by doing the following steps:

1.   It estimates the value of the baselines by minimizing a :math:`\chi^2`
     function (more on this later);
2.   It removes the value of the baselines from each sample in the TOD;
3.   It applies a binning operation on the cleaned TOD, using the same equations
     explained in the section :ref:`mapmaking-binner`.

To provide a concrete example of how the destriper works, we will resume the toy
TOD containing seven samples that we discussed in the section :ref:`mapmaking-binner`.
We will group these samples into two baselines of 4 and 3 samples, respectively.

It's easier to understand what the algorithm does if we play following the rules
of the destriper: instead of thinking of proper 1/f noise, let's pretend that what
we have in the TOD are the *baselines*: constant values that last for
some time and are added to the samples in the TOD. How can the destriper understand
the level of each baseline in the figure above? The trick is easy to understand
if we recall Table :ref:`todsamples-in-mapmaking-table`. Let's consider the first
pixel: it was measured by the first two samples, then the detector moved to another
position in the sky (the second pixel), but it moved back to the first pixel just
while measuring the last sample in the TOD (#7). The point is that the first two samples
#1 and #2 belong to the first baseline, since it lasts 4 pixels, while sample #7 belongs
to the second one. Yet, once we take 1/f noise into account, the estimated I/Q/U
parameter for this pixel must agree. We can rewrite this problem as a :math:`\chi^2`
minimization problem: the destriper looks for the values of the two baselines that
minimize the discrepancy in the values of the pixels as estimated by every sample in the TOD.

Apart from the standard matrices :math:`C_w`, :math:`P`, and :math:`M`, the
destriper requires a new matrix :math:`F,` whose shape is :math:`(N_t, N_b)`:

.. math::

   F = \begin{pmatrix}
   1& 0\\
   1& 0\\
   1& 0\\
   1& 0\\
   0& 1\\
   0& 1\\
   0& 1
   \end{pmatrix}

Don’t be fooled by the fact that the number of columns is the same as the number
of pixels in the map: in this case, the number of columns corresponds to the
number of *baselines* in the TOD! The operator :math:`F` tells which baseline
“owns” the samples in the TOD, and, as you can see, we are assigning
the first four samples to the first baseline and the last three samples to
the last baseline. Applying :math:`F` to a set of :math:`N_t` samples
(the TOD) produces a vector containing :math:`N_b` samples (the baselines). As
it is always the case that :math:`N_b \ll N_t,` this means that :math:`F` is
a very tall and narrow matrix!

The purpose of :math:`F` is to “project” the values of the two baselines
into a 7-element TOD:

.. math::

   F \cdot \begin{pmatrix}a_1\\a_2\end{pmatrix} =
    \begin{pmatrix}
    a_1\\ a_1\\ a_1\\ a_1\\ a_2\\ a_2\\ a_2
    \end{pmatrix}.

The transpose :math:`F^T` represents a linear operator that takes a 7-element
TOD and sums up all the elements belonging to the same baseline:

.. math::

    F^T \cdot \begin{pmatrix}
    y_1\\ y_2\\ y_3\\ y_4\\ y_5\\ y_6\\ y_7
    \end{pmatrix} =
    \begin{pmatrix}y_1 + y_2 + y_3 + y_4\\ y_5 + y_6 + y_7\end{pmatrix}.

At the basis of the destriper there is the operator :math:`Z,` which is defined as
follows:

.. math::

   Z = I - P\cdot M^{-1}\cdot P^T\cdot C_w^{-1}

(:math:`I` is the identity operator), and it is applied to a TOD: :math:`Z\cdot y`.
The purpose of the operator is to “clean up” the TOD from all the components that
are not white noise. It does so by creating a map (note the presence on the right
of the map-binning operator :math:`M^{-1}\cdot P^T\cdot C_w^{-1}` we discussed
before) and then scanning the map back into a TOD (the last operator :math:`P`
on the left of the map-binning operator). Because of the difference between
the identity operator :math:`I` and this matrix, the result of this
“map-and-scan” operation is subtracted from the TOD sample.

The destriper estimates the vector of baselines :math:`a` by solving iteratively
the following equation, which is the solution of a minimization problem on the
:math:`\chi^2` we qualitatively discussed before:

.. math::

   \left(F^T\cdot C_w^{-1}\cdot Z\cdot F\right) a = F^T\cdot C_w^{-1}\cdot Z\cdot y

This equation is of the form :math:`Ax = b,` where :math:`A` and :math:`b` are
known and :math:`x` is the quantity to determine. (The symbol :math:`A` is commonly
found in linear algebra textbooks, so we will switch to this notation even if
KS2009 uses :math:`D`.) The solution would just be :math:`x = A^{-1}b`, but
there are two problems with this formula:

1. Matrix :math:`A` is too large to be inverted;
2. Matrix :math:`A` is not invertible!

The second point is alarming, and it might sound like an irrecoverable
problem. The fact that :math:`\det A = 0` stems from the fact that the solution to
the destriping equation is not unique, as if :math:`a` is a solution, then
:math:`a + K` is still a solution for any scalar constant :math:`K.` (Remember, the
purpose of the destriper is to make the many measurements for I/Q/U within each
pixel *consistent* once it subtracts the baselines and the consistency is the same
if it shifts all the baselines by the same amount!) We are looking for
a solution :math:`a` that is orthogonal to the null space of :math:`A`.

We can solve both problems by employing the fact that :math:`A` is a symmetric
semi-definite matrix and thus employing the so-called
`Conjugate Gradient (CG) method <https://en.wikipedia.org/wiki/Conjugate_gradient_method>`_,
which is able to produce a solution for the problem :math:`Ax = b` even
if :math:`A` is singular, because it simply minimizes the quantity :math:`Ax - b`
without trying to invert :math:`A`. If you are curious about the details of
the algorithm, a good pedagogical reference is :cite:`1994:shewchuk:conjugategradient`.

The way the algorithm works is to start from a guess for :math:`x` (the set of
baselines), which must be orthogonal to the null-space of :math:`A`; in our
case, it is enough to require that the mean value of the first guess of the baselines
is zero, i.e., :math:`\sum_i x_i = 0`. Starting from guess :math:`x^{(0)},` the
algorithm produces a new guess :math:`x^{(1)}` such that :math:`r^{(1)} = Ax^{(1)} - b` is
closer to zero than :math:`r^{(0)} = Ax^{(0)} - b`. The procedure keeps going until the
residual :math:`r^{(n)} = Ax^{(n)} - b` is small enough, always satisfying the
fact that :math:`\sum_i x_i^{(n)} = 0` for any :math:`n.` Thus, the final solution
will have the property that the average value of the baselines will be zero.

The CG algorithm requires iterations to continue until the residuals :math:`r^{(n)}`
are “small enough”. But how can we tell this? Vector :math:`r^{(n)}` contains
:math:`N_b` elements, corresponding to the residual for each baseline, and it might
be that some of the residuals are small and some are not. The most common way to
deal with this is to compute some norm over :math:`r^{(n)}` to produce a
single scalar and then to check whether this value is below some threshold.
There are several possible definitions for the norm:

1. The standard :math:`L_2` norm (Euclidean): :math:`\left\|r^{(n)}\right\|^2`;
2. The :math:`L_\infty` norm: :math:`\max_i\left|r_i^{(n)}\right|`.

Function :func:`.make_destriped_map` adopts :math:`L_\infty`: it is
stricter than :math:`L_2`, because it does not wash out the
presence of a few large residuals even if all the others are negligible.

The convergence of the Conjugated Gradient can be controlled by the
following fields in the :class:`.DestriperParameters` class:

- ``iter_max``: the maximum number of iterations, i.e., the upper limit for :math:`n`.
- ``threshold``: the CG algorithm stops when the :math:`L_\infty` norm of
  the residuals :math:`r^{(n)}` is smaller than ``threshold`` times the norm of
  the initial residuals :math:`r^{(0)}`. The threshold is relative because the
  scale of the residuals depends on the data (units, noise level, length of the
  baselines).
- ``samples_per_baseline``: this can either be an integer, in which case it will
  be used for *all* the baselines, or a list of 1D arrays, each containing the
  length of each baseline for each observation passed through the parameter
  ``observations``. Note that if you provide an integer, it might be that not all
  baselines will have exactly that length: it depends on whether the number
  :math:`N_t` of samples in the TOD is evenly divisible by ``samples_per_baseline``
  or not. The algorithm tries to make the number of elements per baseline as evenly
  as possible.
- ``use_preconditioner``: if this flag is ``True``, the preconditioning matrix
  :math:`F^T\cdot C_w^{-1}\cdot F` will be used with the CG algorithm. This
  might speed up the convergence.

Once the destriper has completed the process, the following fields in the
:class:`.DestriperResult` object can be inspected to check how the CG iterations
went:

- ``converged``: a Boolean flag telling whether the ``threshold`` was reached
  (``True``) or not (``False``)
- ``history_of_stopping_factors``: a list of values of the :math:`L_\infty`
  norm applied to the residuals :math:`r^{(n)},` one per each iteration of
  the CG algorithm. Inspecting those values might help in understanding if
  the destriper was not able to converge because of a too small value of
  ``iter_max``.

The baselines are saved in the field ``baselines`` of the :class:`.DestriperResult`
class; this is a list of 2D arrays, where each element in the list is
associated with one of the observations passed in the parameter ``observations``. The
shape of each 2D arrays is :math:`(N_d, N_b),` where
:math:`N_d` is the number of detectors for the observation and :math:`N_b` is
the number of baselines. A visual representation of the memory layout of
the field ``baselines`` is shown in the following figure.

.. figure:: images/destriper-baselines-memory-layout.svg

    Memory layout for baselines.

The image assumes the baselines contain data for two detectors, A and B.
In the **upper image**, the baselines are shown as horizontal lines that span
the time range covered by the two (consecutive) observations. We use continuous
lines for the baselines of detector A and dashed lines for B.
Note that the number of baselines in the first :class:`.Observation` object
(5) differs from the number in the second object (3). The **lower image** offers
a visual representation of the layout of the ``baselines`` field in the class
:class:`.DestriperResult`: a Python list of two elements, each containing 2D
arrays with shape :math:`(N_d, N_b)`. The *i*-th row of each 2D array contains
the baselines for the *i*-th detector.

The field ``baseline_errors`` has the same memory layout as ``baselines``
and contains a rough estimate of the error per each baseline, assuming that
the noise in the baselines is not correlated. (Unrealistic!) Finally,
the field ``baseline_lengths`` is a list of 1D integer arrays of :math:`N_b`
elements containing the number of samples in each baseline; it should match
the value provided in the field ``samples_per_baseline`` in the class
:class:`.DestriperParameters`.

Once the destriper has computed a solution for the destriping equation, you
can ask to remove the baselines from the TOD using one of the functions
:func:`.remove_baselines_from_tod` or :func:`.remove_destriper_baselines_from_tod`.

You can save the results of the destriper using the function
:func:`.save_destriper_results` and load them back again with the
:func:`.load_destriper_results`. Note that if you are running your code
using MPI, you should call both functions on *all* the MPI processes,
and the number of processes should be the same between the two calls.

In addition, func:`.make_destriped_map` can accept a custom set of baselines
as input. The destriper will skip the CG iterations and proceed directly to
the map-making step if these have the correct dimensions.

How the N_obs matrix is stored
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The destriper uses a different method to store the matrix :math:`M` in
memory. As the 3×3 sub-blocks of this matrix need to be inverted often
during the CG process, the function :func:`.make_destriped_map` decomposes
each block using `Cholesky decomposition
<https://en.wikipedia.org/wiki/Cholesky_decomposition>`_: each 3×3
matrix :math:`M_i` associated with the pixels in the map is decomposed
into

.. math::

   M_i = L_i L_i^T,

where :math:`L` is a lower-triangular matrix, and only the nonzero
coefficients of the matrix are saved. The advantages are twofold:

1. Less memory is required;
2. Calculating the inverse :math:`M^{-1}` is faster and more accurate.

The fields are saved in an instance of the class :class:`.NobsMatrix`,
which contains the following fields:

- ``nobs_matrix`` is a 2D array of shape :math:`(N_p, 6)`, containing
  the nonzero components of the :math:`N_p` matrices;
- ``valid_pixel`` is a 1D Boolean array containing :math:`N_p` elements:
  each of them is ``True`` if the corresponding matrix :math:`M_i`
  was invertible (i.e., it was observed with at least three non-degenerate
  attack angles), ``False`` otherwise;
- ``is_cholesky`` is a flag that tells whether ``nobs_matrix`` contains
  the nonzero coefficients of the many :math:`L_i` matrices or the
  lower triangular part of :math:`M_i`. After a successful call to
  :func:`.make_destriped_map`, this should always be ``True``: it is
  set to ``False`` during the execution of the destriper but updated
  to ``True`` before the CG iteration starts.

Given that it is often useful to have access to matrix :math:`M^{-1}`,
the method :meth:`.NobsMatrix.get_invnpp` computes this inverse as
a 3D array with shape :math:`(N_pix, 3, 3)`, where the first index
runs over all the pixels and the last two dimensions are used to
store the value of :math:`M_i^{-1}`, the noise covariance of the binned
I, Q, U in the pixel. It does not include the uncertainty of the baselines.

The pixels where :math:`M_i` cannot be inverted (too few hits or angles)
are set to ``UNSEEN`` (:data:`healpy.UNSEEN`) in the binned and destriped
maps and in the result of :meth:`.NobsMatrix.get_invnpp`, as in the maps
of the binner and of the pair-differencing.


Data splits
^^^^^^^^^^^

Similarly to the function :func:`.make_binned_map`,
:func:`.make_destriped_map` too can provide data splits both in time
and detector space. Given that the splits are implemented in the same
way, refer to the documentation of :func:`.make_binned_map` for more
details.

The difference is that each split is applied to the TOD before the
destriper runs. Therefore, the destriper will only use the samples
within the split to compute the baselines.

The parameters `flags` and `flag_mask` work as in :func:`.make_binned_map`:
flagged samples are excluded both from the maps and from the estimation
of the baselines.


BrahMap GLS mapmaker
--------------------

If you have installed the `BrahMap <https://github.com/anand-avinash/BrahMap>`_, you
can use it seemlessly within the LiteBIRD Simulation Framework through
:func:`.make_brahmap_gls_map`. This provides a high-level interface with BrahMap to
perform optimal mapmaking with different noise covariance operators. These operators
can be defined using BrahMap and can be used in the interface directly.

The MPI communicator used in map-making must be the one that contains
exclusively all the data needed for map-making. In case of `litebird_sim`, the
communicator `lbs.MPI_COMM_WORLD`. Therefore, it is a suitable communicator to be
used in map-making. Hence, communicator used by
`BrahMap` must be updated as following before using any other `BrahMap`
function with `litebird_sim` data:
`brahmap.MPI_UTILS.update_communicator(comm=lbs.MPI_COMM_WORLD)`

.. code-block:: python

  # Creating the inverse white noise covariance operator
  inv_cov = brahmap.InvNoiseCovLO_Uncorrelated(
      diag=[...],       # Diagonal elements of the inverse of white noise covariance
                        # matrix

      dtype=np.float64, # Numerical precision of the operator
  )

  # Performing the GLS map-making
  gls_result = brahmap.LBSim_compute_GLS_maps(
      nside=nside,                    # Nside parameter for the output healpix map
      observations=sim.observations,  # List of observations from litebird_sim
      components="tod",                # TOD components to be used in map-making
      inv_noise_cov_operator=inv_cov, # Inverse noise covariance operator
      dtype_float=np.float64,         # Numerical precision to be used in map-making
  )

`gls_result` obtained above is an instance of the class `LBSimGLSResult`. The
output maps can be accessed from this object with `gls_result.GLS_maps`.
For further details refer to
`BrahMap documentation <https://anand-avinash.github.io/BrahMap/>`.


pysanepic GLS mapmaker
----------------------

`pysanepic <https://github.com/litebird/pysanepic>`_ is a standalone Python
port of the SANEPIC GLS map-maker. If it is installed (see
:ref:`install-dependencies`), :func:`.make_sanepic_gls_map` (or
:meth:`.Simulation.make_sanepic_gls_map`) computes GLS maps accounting for
1/f noise: it solves :math:`(P^T N^{-1} P)\, m = P^T N^{-1} d` with a
preconditioned conjugate gradient (PCG).

The inverse noise covariance :math:`N^{-1}` of each detector is built from
the same parameters used to simulate the noise (``net_ukrts``,
``fknee_mhz``, ``alpha``, ``fmin_hz``) and is applied in Fourier space on
chunks of ``params.chunk_s`` seconds; noise correlations between different
chunks and between different detectors are neglected. Pass the spectral
shape used to simulate the noise as ``noise_model``: ``"toast"`` (the
default of :func:`.add_noise_to_observations`) or ``"keshner"``, the one
generated with ``engine="ducc"``. With
:math:`\alpha = 1` the two differ by up to a factor :math:`\sqrt{2}` near
:math:`f_\text{knee}`, so a wrong choice gives a slightly noisier map.

Flagged samples are excluded with ``flags``, the names of the
:class:`.Observation` attributes that hold them (per detector, like
``"local_flags"``, or common to all detectors, like ``"global_flags"``;
nonzero means excluded, or only the bits in ``flag_mask``, as in
:func:`.make_binned_map`). pysanepic fits them with unknowns of their own, so
that the maps are the exact GLS solution without them; long gaps split the
chunks (``split_gap_s`` in ``GLSParameters``). Other treatments of the flagged
samples and of the padding margins are chosen with ``GLSParameters.gaps``, a
``pysanepic.Gaps`` (pysanepic 0.7.0 or later; it replaces ``flag_method`` and
``pad_fill``, see the changelog of pysanepic for the correspondence):

.. code-block:: python

  from pysanepic import Gaps, GLSParameters, Polynomial

  GLSParameters(gaps=Gaps())                         # default: one unknown per flagged sample
  GLSParameters(gaps=Gaps(unknowns="offset"))        # one offset per run of flagged samples
  GLSParameters(gaps=Gaps(unknowns=Polynomial()))    # a polynomial per run
  # steep 1/f noise: margins filled with the conditional mean of the noise, and
  # two more solves to remove the bias of the fill (not with calibration,
  # sky_model, templates or subpixel_order)
  GLSParameters(
      pad_s=4 * 3600.0,
      gaps=Gaps(margin_fill="conditional_mean", refill_iterations=2),
  )

When the noise spectra are not known, :func:`.estimate_sanepic_noise` (or
:meth:`.Simulation.estimate_sanepic_noise`) estimates them from the residual
of a first map, averaging over all the observations of each detector, and
the result is passed back to the map-maker (this needs pysanepic 0.4.0 or
later):

.. code-block:: python

  first = sim.make_sanepic_gls_map(nside=nside, params=params)
  noise = sim.estimate_sanepic_noise(first)  # {detector name: spectrum}
  result = sim.make_sanepic_gls_map(nside=nside, params=params, noise=noise)

With ``fit="toast"`` or ``fit="keshner"`` the spectra are fitted with a 1/f
model instead of being tabulated.

The residual is that of the whole TOD model fitted by the map-maker (with
pysanepic newer than 0.6.4): the maps and their sub-pixel gradient, the gains
and the dipole with ``calibration``, and the fitted templates. Call it with
the observations, ``components``, ``flags`` and ``correlation`` of the
map-making call, and, with calibration, the same ``dipole_component``:

.. code-block:: python

  first = sim.make_sanepic_gls_map(
      nside=nside, params=params, calibration=cal, dipole_component="dipole"
  )
  noise = sim.estimate_sanepic_noise(first, dipole_component="dipole")

Noise correlated between detectors, simulated with the common-mode model of
:func:`.add_noise_to_observations` (``noise_type="correlated"``), is modelled
by passing the same ``correlation`` dictionary to the map-maker: the
detectors of each group of an observation become a ``pysanepic.DetectorGroup``
with one common mode (this needs pysanepic 0.4.0 or later; the
``corr_matrix`` model is not supported):

.. code-block:: python

  correlation = {"group_by": "wafer", "rho": 0.5}
  sim.add_noise(noise_type="correlated", correlation=correlation)
  result = sim.make_sanepic_gls_map(nside=nside, params=params, correlation=correlation)

The common modes can also be estimated from the data instead of taken from
the model: :func:`.estimate_sanepic_noise` with the same ``correlation``
averages the cross-spectra of the residuals of the detectors of each group
over the observations and fits them with ``n_modes`` common modes (default
1) plus the own noise of each detector, so that only the groups are used
from ``correlation`` (not ``rho`` nor the spectrum of the mode). Common modes
slow down the PCG: ``GLSParameters(coarse_nside=1)`` brings the iterations
back to those of uncorrelated noise.

.. code-block:: python

  params = GLSParameters(chunk_s=86400.0, tol=1e-10, coarse_nside=1)
  first = sim.make_sanepic_gls_map(nside=nside, params=params)  # correlation ignored
  noise = sim.estimate_sanepic_noise(first, correlation=correlation)
  result = sim.make_sanepic_gls_map(
      nside=nside, params=params, noise=noise, correlation=correlation
  )

Correlations exist only between detectors of the same :class:`.Observation`:
keep the correlated detectors together (e.g. ``n_blocks_det=1``) and
distribute the observations over the processes.

With ``calibration`` (a ``pysanepic.CalibrationParameters``), pysanepic fits
one gain per detector and period together with the maps, using the dipole as
calibrator. The dipole of each sample is read from a TOD component, e.g.
filled by :meth:`.Simulation.add_dipole` with the settings used for the data;
it is subtracted from the calibrated TOD, and its orbital part sets the
absolute calibration. A ``sky_model`` (maps, or alm as ``SphericalHarmonics``
interpolated at the pointing, which removes the pixelization error of its
structure below the pixel size) is passed to pysanepic (0.5.0 or later), and
``templates`` (``pysanepic.Template``, pysanepic 0.6.0 or later) are fitted
with the maps: sky signals (e.g. the derivative of the foregrounds with
respect to frequency, for bandpass mismatch) or TOD components of the
observations with the name of the template (e.g. a thermometer), with one
amplitude per detector (also summing to zero), one common to all, or one per
period. See the pysanepic documentation for the masks and the details.

.. code-block:: python

  from pysanepic import CalibrationParameters, Template

  sim.add_dipole(component="dipole")  # a TOD component created with create_observations
  result = sim.make_sanepic_gls_map(
      nside=nside,
      params=params,
      calibration=CalibrationParameters(gain_period_s=3600.0, mask=galactic_mask),
      dipole_component="dipole",
      sky_model=sky_alm,                              # CMB + foregrounds at the band centre
      templates={
          "fg_deriv1": Template(sky=dfg_dnu_alm, sum_zero=True),  # dF/dnu at the band centre
          "thermal": Template(),  # the TOD component obs.thermal, one coupling per detector
      },
      template_covariance=True,
  )
  result.gains       # one array per detector and observation of this process
  result.templates   # {"fg_deriv1": {detector name: shift of its band [GHz]}, "thermal": {...}}
  result.template_covariance  # {"labels": [(template, detector), ...], "matrix": ...}

From pysanepic 0.6.5 the binned map of ``sky_model`` put back in the maps
weights the detectors by their white-noise level
(``GLSParameters.binned_weights="noise"``; ``"equal"`` is the behavior of
0.6.4): the maps change only with ``sky_model`` and detectors of different
NETs. ``GLSParameters(subpixel_order=1)`` (or 2, pysanepic 0.6.4 or later)
also fits the gradient (and Hessian) of I within each pixel; it needs the
angles of the samples, which ``pointing_form="auto"`` passes.

With ``sum_zero=True`` the amplitudes of a sky template sum to zero over the
detectors (needed for templates as maps, whose common part is the map); as
alm their common part can be fitted too, which avoids biasing the absolute
calibration when the mean band of the detectors is not at the frequency of
``sky_model`` (see the pysanepic documentation).

pysanepic (0.6.0 or later) has helpers for the templates of polarization
angles and beams, built from the sky model:

- ``pysanepic.pol_angle_template`` (the polarization angle errors of the
  detectors) and ``pysanepic.fwhm_template`` (their FWHM differences) are
  sky templates: pass them in ``templates`` as they are;
- pointing offsets and ellipticities of the beams turn with the detector, so
  they are TOD templates, the derivatives of the sky model along the axes of
  each detector at its pointing. :func:`.compute_sanepic_beam_templates` (or
  :meth:`.Simulation.compute_sanepic_beam_templates`) computes them and
  stores them as TOD components of the observations (``offset_x``,
  ``offset_y``, ``ell_plus``, ``ell_cross``, each ``(n_detectors,
  n_samples)``), and returns the ``pysanepic.Template`` objects that tell
  the map-maker to fit them;
- ``pysanepic.beam_parameters`` turns the fitted amplitudes into the offsets
  and the axes of the beams.

To use the beam templates in the map-maker:

1. call :meth:`.Simulation.compute_sanepic_beam_templates` before
   :meth:`.Simulation.make_sanepic_gls_map`, with the same
   ``output_coordinate_system`` (and, with the low-level functions, the
   same observations, ``pointings`` and ``hwp``);
2. pass the dict it returns in ``templates``, with its keys unchanged: a
   template without ``sky`` is fitted to the TOD component of the
   observations with its name, so the keys are what links the two calls.
   Add the other templates to the same dict;
3. pass the same sky model as ``sky_model``: the templates are derivatives
   of it, its TOD is subtracted from the data, and as alm it makes
   pysanepic use the pointings as angles;
4. keep the dict: ``pysanepic.beam_parameters(result, templates)`` reads
   from it which amplitudes sum to zero.

The sky model must be alm, smoothed with the mean beam of the detectors.

.. code-block:: python

  import pysanepic

  # sky_alm: CMB + foregrounds through the mean beam, a SphericalHarmonics in Galactic coordinates
  templates = sim.compute_sanepic_beam_templates(sky_model=sky_alm)  # 1: offsets, ellipticity
  templates["pol_angle"] = pysanepic.pol_angle_template(sky_alm.values)  # sky templates
  templates["fwhm"] = pysanepic.fwhm_template(sky_alm.values)
  result = sim.make_sanepic_gls_map(
      nside=nside,
      params=params,
      sky_model=sky_alm,     # 3: the same model
      templates=templates,   # 2: the keys name the TOD components
  )
  result.templates["offset_x"]   # {detector name: offset [rad]}
  result.templates["pol_angle"]  # {detector name: angle error - mean [rad]}
  beams = pysanepic.beam_parameters(result, templates, sigma=sigma_of_the_mean_beam)  # 4
  beams["det0"]  # offset_x, offset_y [rad], c_plus, c_cross, delta_sigma2 [rad^2], sigma_major, ...

  for obs in sim.observations:   # free the memory of the components (4 TODs per detector)
      for name in ("offset_x", "offset_y", "ell_plus", "ell_cross"):
          delattr(obs, name)

Only the offsets: ``compute_sanepic_beam_templates(sky_model=sky_alm,
ellipticity=False)`` (2 TODs per detector). The templates can be combined
with calibration and with the other templates (e.g. the bandpass ones):
the amplitudes are then inside the gains, and ``template_covariance=True``
shows how much they are correlated.

The offsets are in the frame of the polarization angle of the detector, at
ψ + ``pol_angle_rad``: a detector quaternion rotated by a small angle ρ
about the x (y) axis of the focal plane moves the beam by ρ along the axis at
ψ (ψ + 90°), so the fitted offsets are that displacement rotated by
``-pol_angle_rad`` (checked in ``test/test_sanepic.py``). Without HWP the
ellipticities sum to zero over the detectors (their common part leaks the
temperature into Q/U exactly as a polarization map); with an HWP they are
free. See the pysanepic documentation for what the amplitudes are and how
they are computed.

The HWP synchronous signal (HWPSS) is fitted with
:meth:`.Simulation.compute_sanepic_hwpss_templates` (or
:func:`.compute_sanepic_hwpss_templates`; pysanepic 0.7.0 or later): cosines
and sines of the harmonics of the HWP angle χ, with amplitudes per detector
and period that drift linearly in each period. As for the beams, the waves are
stored as TOD components of the observations, and the dict returned goes in
``templates`` with its keys unchanged:

.. code-block:: python

  templates = sim.compute_sanepic_hwpss_templates(harmonics=(1, 2, 4), period_s=86400.0)
  result = sim.make_sanepic_gls_map(nside=nside, params=params, templates=templates)
  result.templates["hwpss2_cos"]  # one array per detector and observation, one value per period
  result.templates["hwpss2_cos_drift"]  # change from the middle to the end of each period

  for obs in sim.observations:   # free the memory of the components
      for name in templates:
          delattr(obs, name)

Harmonic 4 is also that of the polarization of the sky: the two are separated
by the variation of ψ, so ``period_s`` must be much longer than one spin.

The components are shared by the detectors of an observation, but pysanepic
keeps its own copy of each template for each detector (4 bytes per sample with
the default ``GLSParameters.template_dtype``): 16 templates with the default
four harmonics and drifts, so ask only for the harmonics that are needed.

With a rotating HWP the polarization is modulated around four times the HWP
frequency, while the intensity, the dipole and the 1/f noise are at lower
frequencies. ``GLSParameters(stokes="QU")`` (pysanepic 0.7.1 or later) solves
for Q and U alone, with the noise of each detector wrapped in a
``pysanepic.HighPassNoise``, whose weights are zero below a cutoff; pass it
with ``noise``:

.. code-block:: python

  from pysanepic import GLSParameters, HighPassNoise, OneOverFNoise

  cutoff_hz = 2 / 3 * hwp_frequency_hz
  noise = {
      det.name: HighPassNoise(
          noise=OneOverFNoise(
              net_ukrts=det.net_ukrts,
              fknee_hz=det.fknee_mhz / 1e3,
              alpha=det.alpha,
              fmin_hz=det.fmin_hz,
          ),
          cutoff_hz=cutoff_hz,
      )
      for det in detectors
  }
  result = sim.make_sanepic_gls_map(
      nside=nside,
      params=GLSParameters(stokes="QU", pad_s=4 / cutoff_hz),
      noise=noise,
  )
  q, u = result.maps[1:]  # result.maps[0] is healpy.UNSEEN

I is not solved, so ``calibration``, ``sky_model`` and
:func:`.estimate_sanepic_noise` cannot be used with these maps. See the
pysanepic documentation for the choice of the cutoff and of ``pad_s``.

To keep the solar dipole in the maps, put only the orbital dipole in the
component (an orbit with ``solar_velocity_km_s=0``) and the solar dipole in
``sky_model`` as alm, so that its gradient within the pixels is modelled.

The pointings are computed in ``output_coordinate_system`` (as in the other
map-makers) and passed to pysanepic, which then does not rotate them, as
HEALPix pixels at ``nside`` or as angles (θ, φ, ψ), with ``pointing_form``:
``"pixels"``, ``"angles"`` or ``"auto"`` (default), which passes the angles
only when ``sky_model`` or a template is given as alm, since they
are interpolated at the exact pointing. The maps are the same; the pixels
keep less memory per detector.

The calibration keeps all the detectors in memory and each iteration is a
full GLS solve. The HWP angle and
the polarization efficiency of the detectors are taken into account:

.. code-block:: python

  from pysanepic import GLSParameters

  result = sim.make_sanepic_gls_map(
      nside=nside,
      params=GLSParameters(chunk_s=86400.0, tol=1e-8),
  )
  result.maps        # I, Q, U (healpy.UNSEEN where not solved)
  result.hit_map
  result.converged, result.iterations

The low-level function works on a list of observations and accepts the
same arguments as the other map-makers to select the TOD components and
the pointings:

.. code-block:: python

  result = lbs.make_sanepic_gls_map(
      nside=nside,
      observations=sim.observations,
      hwp=sim.hwp,
      components=["tod", "noise"],   # summed before map-making
  )

The settings of the map-maker are collected in a
``pysanepic.GLSParameters`` object, which litebird_sim passes unchanged
to pysanepic:

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Field
     - Default
     - Meaning
   * - ``chunk_s``
     - 3600
     - :math:`N^{-1}` is applied independently on chunks of this
       duration [s]. Since :func:`.add_noise_to_observations` generates
       the noise of each :class:`.Observation` independently, chunks as
       long as the observations are the natural choice.
   * - ``pad_s``
     - 0
     - Extend each chunk on both sides before the FFT (SANEPIC's
       "inpaint"), to reduce the effects of its wrap-around; useful only
       with a steep 1/f noise. ``gaps.margin_fill`` is what the margins hold.
   * - ``gaps``
     - ``Gaps()``
     - The treatment of the flagged samples and of the padding margins
       (``pysanepic.Gaps``, see above).
   * - ``split_gap_s``
     - 300
     - Runs of flagged samples at least this long [s] split the chunk.
   * - ``stokes``
     - ``"IQU"``
     - The maps to solve for: ``"IQU"``, ``"I"`` or ``"QU"`` (see above). It
       replaces ``pol`` from pysanepic 0.7.1.
   * - ``preconditioner``
     - ``"block"``
     - ``"block"``: the inverse of the 3×3 I/Q/U block of each pixel;
       ``"jacobi"``: the original SANEPIC choice.
   * - ``min_pol_rcond``
     - 0.01
     - Q and U are solved only in pixels whose coverage in polarization
       angles is good enough to separate them.
   * - ``tol``, ``maxiter``
     - 1e-12, 2000
     - The PCG stops when :math:`|r|^2/|b|^2` is below ``tol``.
   * - ``angle_dtype``
     - ``np.float32``
     - Storage of twice the polarization angle (float32: error ~1e-7 rad).

A few practical notes:

- **MPI**: every MPI process must call the function. Each process uses
  the detectors and the time spans of its own observations, and at the end
  every process holds the full maps. Pointings are computed on the fly
  (unless they are stored in the observations) for one detector at a
  time.
- **Threads**: by default each process uses the number of threads
  returned by :func:`.resolve_nthreads`, i.e., ``OMP_NUM_THREADS``; use
  the number of cores of a node divided by the number of MPI processes
  running on it.
- **Pixels**: litebird_sim computes the HEALPix pixel of each sample
  (int32, ``RING`` ordering, in ``output_coordinate_system``), with the
  same pixelization as the other map-makers, and passes it to pysanepic
  as a ``pysanepic.Pointing`` together with the orientation ψ; this
  needs pysanepic 0.1.0 or later.
- **Memory**: besides the TOD, pysanepic needs about 8 bytes per sample
  (the pixel index and twice the polarization angle) plus a few maps per
  thread.
- **Tolerance**: the default ``tol=1e-12`` is the one of SANEPIC. In a
  test with 16 detectors and 7 days of data, ``tol=1e-8`` needed 10
  iterations instead of 28, and the maps differed from the default ones
  by less than 1% of their difference from a binned map.
- Data splits are not supported yet: to make maps of a subset of the
  data, pass only the relevant observations to
  :func:`.make_sanepic_gls_map`.

If ``append_to_report`` is ``True`` (the default),
:meth:`.Simulation.make_sanepic_gls_map` adds the settings and the
convergence of the PCG to the report. More details on the algorithm, and
on how to use pysanepic without litebird_sim, are in the `pysanepic
documentation <https://github.com/litebird/pysanepic#readme>`_ and its
example notebooks.

Example: a complete run
^^^^^^^^^^^^^^^^^^^^^^^

A run from the simulation to the maps, with the gains calibrated on the
dipole, the sky model as alm, a bandpass template and the TOD of a
thermometer as templates, and the covariance of their amplitudes. The
pieces to adapt are marked in the comments: the sky (here random), the
instrument and the scanning strategy (here 4 detectors at 1 Hz for 7 days,
about 2 minutes on a laptop), and the systematics in the data (here a gain
per detector and day and a thermal pickup, added by hand). With MPI, run the
same script with ``mpirun``: every process calls
:meth:`.Simulation.make_sanepic_gls_map` and gets the full maps.

.. code-block:: python

  import astropy.time
  import healpy as hp
  import numpy as np

  import litebird_sim as lbs
  from pysanepic import CalibrationParameters, GLSParameters, Template

  nside, n_days = 64, 7
  gal = lbs.CoordinateSystem.Galactic

  # ---- the sky at the band centre, as alm (Galactic, K_CMB, mmax = lmax) ----
  # here a random CMB-like sky and a "dust" with constant spectral index; in a
  # real run: CMB + foregrounds from PySM, smoothed with the beam
  lmax = 3 * nside - 1
  np.random.seed(1)
  cmb_alm = np.array([hp.synalm(1e-10 / (1 + np.arange(lmax + 1)) ** 2, lmax=lmax) for _ in range(3)])
  fg_alm = np.array([hp.synalm(1e-9 / (1 + np.arange(lmax + 1)) ** 2.5, lmax=lmax) for _ in range(3)])
  nu0, beta = 140.0, 1.5
  dfg_dnu_alm = fg_alm * beta / nu0  # dF/dnu at nu0 (e.g. (F(nu0 + 1 GHz) - F(nu0 - 1 GHz)) / 2)
  sky_alm = cmb_alm + fg_alm

  # ---- the simulation: 4 detectors, one observation per day ----------------
  sim = lbs.Simulation(
      start_time=astropy.time.Time("2030-01-01T00:00:00"),
      duration_s=n_days * 86400.0,
      random_seed=12345,
  )
  sim.set_instrument(lbs.InstrumentInfo(name="instr", spin_boresight_angle_rad=np.radians(50)))
  detectors = [
      lbs.DetectorInfo(
          name=f"det{i}",
          sampling_rate_hz=1.0,
          net_ukrts=50.0,
          fknee_mhz=20.0,
          alpha=1.0,
          fmin_hz=1e-5,
          pol_angle_rad=a,
          bandcenter_ghz=nu0,
      )
      for i, a in enumerate(np.radians([0, 90, 45, 135]))
  ]
  sim.create_observations(
      detectors=detectors,
      num_of_obs_per_detector=n_days,  # one per day: the chunks of the map-maker
      tods=[
          lbs.TodDescription(name=c, dtype=np.float64, units=lbs.Units.K_CMB, description=c)
          for c in ("tod", "dipole", "thermal")
      ],
  )
  sim.set_scanning_strategy(
      lbs.SpinningScanningStrategy(
          spin_sun_angle_rad=np.radians(45),
          precession_rate_hz=1 / (192.348 * 60),
          spin_rate_hz=0.05 / 60,
      ),
      delta_time_s=60,
  )
  sim.prepare_pointings()

  # ---- the data: d = g (sky + dipole) + thermal pickup + 1/f noise ----------
  sim.fill_tods(maps=lbs.SphericalHarmonics(values=sky_alm, lmax=lmax, coordinates=gal))
  sim.add_dipole()                    # into "tod"
  sim.add_dipole(component="dipole")  # the calibrator, for the map-maker
  rng = np.random.default_rng(7)
  coupling = {d.name: 1e-3 * rng.normal() for d in detectors}
  for obs in sim.observations:
      for i, name in enumerate(obs.name):
          obs.tod[i] *= 1 + 1e-2 * rng.normal()  # a gain per detector and day
          # a thermometer reading (here a random drift) seen through a coupling
          obs.thermal[i] = np.cumsum(rng.normal(size=obs.n_samples_process)) * 1e-3
          obs.tod[i] += coupling[name] * obs.thermal[i]
  sim.add_noise(noise_type="one_over_f", model="toast")

  # ---- the GLS maps -----------------------------------------------------------
  params = GLSParameters(chunk_s=86400.0, tol=1e-10)
  galaxy = np.abs(hp.pix2vec(nside, np.arange(12 * nside**2))[2]) > np.sin(np.radians(10))  # 1 = used
  result = sim.make_sanepic_gls_map(
      nside=nside,
      params=params,
      noise_model="toast",  # the spectral shape of add_noise
      calibration=CalibrationParameters(gain_period_s=86400.0, mask=galaxy),
      dipole_component="dipole",
      sky_model=lbs.SphericalHarmonics(values=sky_alm, lmax=lmax, coordinates=gal),
      templates={
          "fg_deriv1": Template(sky=dfg_dnu_alm, sum_zero=True),  # bandpass mismatch: band shifts [GHz]
          "thermal": Template(),  # the TOD component obs.thermal, one coupling per detector
      },
      template_covariance=True,
  )
  result.maps          # (3, npix) I, Q, U in K, healpy.UNSEEN where not solved
  result.gains         # one array per detector and observation of this process
  result.templates     # {"fg_deriv1": {"det0": ..., ...}, "thermal": {"det0": ..., ...}}
  sigma = np.sqrt(np.diag(result.template_covariance["matrix"]))
  for (name, det), s in zip(result.template_covariance["labels"], sigma):
      print(f"{name} {det}: {result.templates[name][det]:+.2e} +- {s:.1e}")


Notes on the choices:

- one :class:`.Observation` per day and ``chunk_s=86400.0``: the noise of
  each observation is generated independently, so the chunks of
  :math:`N^{-1}` follow them; the gains (``gain_period_s``) need not;
- ``noise_model`` must be the spectral shape used by :meth:`.Simulation.add_noise`;
- the dipole is in ``"tod"`` (the data) and in ``"dipole"`` (the calibrator,
  subtracted from the calibrated TOD): its orbital part sets the absolute
  calibration;
- the sky model and the templates as alm need the angles of the pointings,
  passed automatically (``pointing_form="auto"``); with the sky model, the
  Galactic mask of the gains can be smaller than without, as the structure
  below the pixel size is modelled;
- a template without ``sky`` takes its TOD from the component with its name
  (``obs.thermal``); one with ``sky`` is sampled at the pointing of each
  detector. With ``sum_zero=True`` the bandpass amplitudes are the shifts of
  the bands with respect to their mean;
- ``template_covariance=True`` costs one more PCG solve per amplitude
  (8 here): skip it in production runs with many detectors, or use it to
  check which templates are degenerate (e.g. the first and second
  derivatives of the foregrounds).



High level interface and data-splits
------------------------------------

The functions :meth:`Simulation.make_binned_map`, :meth:`Simulation.make_pair_differenced_map`,
:meth:`Simulation.make_destriped_map`, and :meth:`Simulation.make_brahmap_gls_map` provide high-level access to the main map-making pipelines
offered in ``litebird_sim``. These interfaces simplify the process of generating maps from simulated data
and are well-integrated into the overall simulation flow via the :class:`Simulation` class.

In addition to single-map outputs, these methods support automatic splitting of the data along both
time and detector axes, enabling efficient generation of subsets for validation, null tests, and systematics control.

Since the class :class:`Simulation` is interfaced to
:func:`litebird_sim.make_binned_map`, :func:`litebird_sim.make_pair_differenced_map`,
and :func:`litebird_sim.make_destriped_map`,
it is able to provide data splits both in time and detector space (see :ref:`mapmaking`
for more details on the splitting and the available options).
In addition, the class contains :meth:`Simulation.make_binned_map_splits`,
which is a wrapper around :func:`litebird_sim.make_binned_map`,
:meth:`Simulation.make_pair_differenced_map_splits`, which is a wrapper
around :func:`litebird_sim.make_pair_differenced_map`,
and :meth:`Simulation.make_destriped_map_splits`, which is a wrapper
around :func:`litebird_sim.make_destriped_map`.
These allow performing the mapmaking on multiple choices
of splits at once (passed as a list of strings).
Indeed, the functions will loop over the cartesian
product of the time and detector splits. The default
behavior is to perform the mapmaking in each combination
and save the result to disk, to avoid memory issues.
In particular, in the case of :meth:`Simulation.make_binned_map_splits`
and :meth:`Simulation.make_pair_differenced_map_splits`,
only the maps (I/Q/U for the binner; Q/U for pair-differencing) are saved to disk,
unless you set ``include_inv_covariance`` to ``True``. This saves the elements of
the inverse covariance as extra fields in the output FITS file.
This default behavior can be changed by setting the ``write_to_disk`` parameter
to ``False``. Then, the function returns a dictionary
containing the full results of the mapmaking for each split.
The keys are strings that describe the split in the
format ``"{Dsplit}_{Tsplit}"``, such as ``"waferL00_year1"``.
On the other hand, the default behavior of
:meth:`Simulation.make_destriped_map_splits` is to save to disk
the complete :class:`mapmaking.DestriperResult` class for each
split as a FITS file. To avoid this and get a dictionary similar to the one returned
by :meth:`Simulation.make_binned_map_splits`, you can set the
``write_to_disk`` parameter to ``False``.

The method :meth:`Simulation.make_destriped_map_splits` also offers the
possibility to recycle the baseline computed from the largest split available.
Indeed, if the flag ``recycle_baselines`` is set to ``True``, that method enforces
the computation of the ``"full_full"`` split and then reuses the baselines
computed for that split for all the other splits.

Before performing the computation, the function :meth:`Simulation.check_valid_splits`
will check whether the requested split is valid (see :ref:`mapmaking`).
This is a wrapper around :func:`litebird_sim.check_valid_splits`. If the
split is not valid, the function will raise a ``ValueError``. In addition, it
will check whether the requested split is compatible with the duration of
the observation and with the detector list. Thus, for example, if the
observation lasts 1 year, the split ``"year2"`` will raise an ``AssertionError``. Similarly,
if the observation is performed with some detector contained in the L00
wafer, the split ``"waferL03"`` will also raise an ``AssertionError``.


Saving files for Madam
----------------------

The function :func:`.save_simulation_for_madam` takes a :class:`.Simulation`
object, a list of detectors and a output path (the default is a subfolder of
the output path of the simulation) and saves a set of files in it:

1. Pointing information, saved as FITS files;
2. TOD samples, saved as FITS files;
3. A so-called «simulation file», named ``madam.sim``;
4. A so-called «parameter file», named ``madam.par``.

These files are ready to be used with the Madam map-maker; you just need
to pass the parameter file ``madam.par`` to one of the executables provided
by Madam (the other ones are referenced by the parameter file). For instance,
the following command will compute the amount of memory needed to run Madam:

.. code-block:: text

    $ inputcheck madam.par

The following command will run Madam:

.. code-block:: text

    $ madam madam.par

Of course, in a realistic situation you want to run ``madam`` using MPI,
so you should call ``mpiexec``, ``mpirun``, or something similar.


Creating several maps with Madam
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are cases where you want to create several maps out of
one simulation. A common case is when you simulate several
components to be put in the TOD and store them in different
fields within each :class:`.Observation` object:

.. code-block:: python

  sim.create_observations(params)

  for cur_obs in sim.observations:
      # We'll include several components in the signal:
      # CMB, white noise, 1/f noise, and dipole
      cur_obs.wn_tod = np.zeros_like(cur_obs.tod)
      cur_obs.oof_tod = np.zeros_like(cur_obs.tod)
      cur_obs.cmb_tod = np.zeros_like(cur_obs.tod)
      cur_obs.dip_tod = np.zeros_like(cur_obs.tod)

      # Now fill each of the *_tod fields appropriately

In cases like this, it is often useful to generate several
sets of maps that include different subsets of the components:

1.  A map including just the CMB and white noise;
2.  A map including CMB, white noise and 1/f, but not the dipole;
3.  A map including all the components.

You could of course call :func:`.save_simulation_for_madam` three
times, but this would be a waste of space because you would end
up with three identical copies of the FITS file containing the
pointings, and the last set of FITS files would contain the same
components that were saved for the first two maps.
(Remember, :func:`.save_simulation_for_madam` saves both the
pointings and the TODs!)

A trick to avoid wasting so much space is to save the FITS files
only once, including *all* the TOD components, and then call
:func:`.save_simulation_for_madam` again for each other map using
``save_pointings=False`` and ``save_tods=False``:

.. code-block:: python

  # This code will generate *three* sets of Madam files:
  # - One including the CMB and white noise
  # - One including 1/f as well
  # - The last one will include the dipole too
  save_files = True

  # Iterate over all the maps we want to produce. For each of
  # them we specify the name of the subfolder where the Madam
  # files will be saved and the list of components to include
  for (subfolder, components_to_bin) in [
      ("cmb+wn", ["wn_tod", "cmb_tod"]),
      ("cmb+wn+1f", ["wn_tod", "oof_tod", "cmb_tod"]),
      ("cmb+wn+1f+dip", ["wn_tod", "oof_tod", "cmb_tod", "dip_tod"]),
  ]:
      save_simulation_for_madam(
          sim=sim,
          params=params,
          madam_subfolder_name=subfolder,
          components=["cmb_tod", "wn_tod", "oof_tod", "dipole_tod"],
          components_to_bin=components_to_bin,
          save_pointings=save_files,
          save_tods=save_files,
       )

       # Set this to False for all the following iterations (maps)
       save_files = False


It is important that the `components` parameter in the call to
:func:`.save_simulation_for_madam` list *all* the components, even
if you ask Madam not to use them in the first and second maps. The reason
is that the function uses this parameter to create a «map» of the
components as they are supposed to appear in the FITS files; for
example, the ``cmb_tod`` field is the *third* in each TOD file, but this
would not be apparent while producing the first map, where it is the
*second* in the list of components that must be used. The ``.par``
file will list the components that need to be used to
create the map, so it will not be confused if the TOD FITS files
contain more components than needed. (This is a neat feature
of Madam.)

.. note::

   To understand how this kind of stuff works, it is useful to
   recap how Madam works, as the possibility to reuse TODs for
   different maps is linked to the fact that Madam requires
   *two* files to be run: the *parameter file* and the *simulation
   file*.

   The *simulation file* represents a «map» of the content of a
   set of FITS files. A simulation file includes no information
   about the map-making process; it just tells how many FITS
   files to read and what is inside each.

   The *parameter file* tells Madam how to create the maps. You
   can ask Madam to skip parts of the TODs in the parameter file.
   For example, you do not want to include the dipole in the output map.

   When you call :func:`.save_simulation_for_madam`, the
   `components` parameter is used to build the *simulation file*:
   thus, if you plan to build more than one map out of the same
   set of components, you want to have the very same simulation
   files because they «describe» what’s in the FITS files. This
   is the reason why we passed the same value to `components`
   every time we called :func:`.save_simulation_for_madam`.

   However, when we create the three *parameter files*, each of them
   differs in the list of components that need to be included.
   If you inspect the three files ``cmb+wn/madam.par``,
   ``cmb+wn+1f/madam.par``, and ``cmb+wn+1f+dip/madam.par``, you
   will see that they only differ for the following lines::

      # cmb+wn/madam.par
      tod_1 = wn_tod
      tod_2 = cmb_tod

      # cmb+wn+1f/madam.par
      tod_1 = wn_tod
      tod_2 = oof_tod
      tod_3 = cmb_tod

      # cmb+wn+1f+dip/madam.par
      tod_1 = wn_tod
      tod_2 = oof_tod
      tod_3 = cmb_tod
      tod_4 = dip_tod


   That's it. The lines with ``tod_*`` are enough to
   do all the magic to build the three maps.


Of course, once the three directories ``cmb+wn``, ``cmb+wn+1f``, and
``cmb+wn+1f+dip`` are created, Madam will run successfully only in
the first one, ``cmb+wn``. The reason is that only that directory
includes the pointing and TOD FITS files! But if you are saving data
on a filesystem that supports `symbolic links
<https://en.wikipedia.org/wiki/Symbolic_link>`_, you can use them to
make the files appear in the other directories too. For instance, the
following commands will create them directly from a Unix shell (Bash,
Sh, Zsh):

.. code-block:: sh

  ln -srv cmb+wn/*.fits cmb+wn+1f
  ln -srv cmb+wn/*.fits cmb+wn+1f+dip

(The ``-s`` flag asks to create *soft* links, the ``-r`` flag requires
paths to be relative, and ``-v`` makes ``ln`` be more verbose.)

If you want a fully authomatic procedure, you can create the symbolic
links in Python, taking advantage of the fact that
:func:`.save_simulation_for_madam` returns a dictionary containing the
information needed to do this programmatically:

.. code-block:: python

   # First map
   params1 = save_simulation_for_madam(sim, params)

   # Second map
   params2 = save_simulation_for_madam(
       sim,
       params,
       madam_subfolder_name="madam2",
       save_pointings=False,
       save_tods=False,
   )

   # Caution: you want to do this only within the first MPI process!
   if litebird_sim.MPI_COMM_WORLD.rank == 0:
       for source_file, dest_file in zip(
           params1["tod_files"] + params1["pointing_files"],
           params2["tod_files"] + params2["pointing_files"],
       ):
           # This is a Path object associated with the symlink that we
           # want to create
           source_file_path = source_file["file_name"]
           dest_file_path = dest_file["file_name"]

           dest_file_path.symlink_to(source_file_path)

You can include this snippet of code in the script that calls
:func:`.save_simulation_for_madam`, so that the procedure will
be 100% automated.


API reference
-------------

.. automodule:: litebird_sim.mapmaking
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: litebird_sim.madam
    :members:
    :undoc-members:
    :show-inheritance:
