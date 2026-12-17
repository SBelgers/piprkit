Changelog
=========

0.2.1
-----

<<<<<<< Updated upstream
=======
- ``save_csv`` and ``load_csv`` keep the baseline correction in the sidecar.
- ``RedilationPhase`` is now ``S·e^(−k·x) + P``, so the rate constant k is positive. This changes the sign of
  ``redilation_v()``, ``redilation_k`` in ``simulate_pupil_measurement`` and ``get_simulation_args``, and of
  ``redilation_k_estimate`` and ``redilation_k_bounds`` in ``PhaseModel``. ``redilation_k_min`` and ``redilation_k_max``
  are positive too, so ``redilation_k_min`` is now the value closest to 0. Code written for 0.2.0 needs these signs
  flipped; 0.2.0 keeps the old convention.

>>>>>>> Stashed changes
0.2.0
-----

- ``transient_plr`` returns the baseline minus the smallest pupil size, instead of the smallest pupil size.
- ``PhaseModel``: the maintained constriction starts at the constriction end.
- ``PupilSeries.split`` keeps up to one extra sample on each side of the window.

0.1.0
-----

First official release.