SHALLOW WATER README
====================

Code for "Application of the Semi-Implicit Scheme to the One-Dimensional
Linearised Shallow Water Equations".

Python files
------------
test_main.py     Main script. Run this to reproduce all results. It runs every
                 experiment for each initial condition and saves figures and CSV files.
test_process.py  Functions used in the project: the C-grid, initial conditions,
                 analytical (d'Alembert) solutions, the semi-implicit solver,
                 and the normalised L2 error.
test_plot.py     Plotting functions called by test_main.py. It does not need to be
                 run directly.

Requirements
------------
Python 3, numpy, scipy, matplotlib.

How to run
----------
Put the three files in the same folder and run:

    python test_main.py

Parameters (domain length, depth, final time, amplitude, grid sizes,
Courant numbers and values of alpha) are set at the top of test_main.py.

Experiments (run for each initial condition)
--------------------------------------------
1. Time evolution
2. Time-step (Courant number) convergence   (Section 5)
3. Spatial convergence                (Section 6)
4. Error against alpha                (Section 7)

Initial conditions: sine_standing, travelling_wave, two_mode
(cosine_standing is also implemented but is not used in the report).

Output
------
Results are saved in shallow_water_output/<initial condition>/ as PNG figures
and CSV files of the errors (alpha_errors.csv, spatial_convergence.csv,
timestep_convergence.csv).
The figures in the report are these PNG files, renamed with the prefix
sine_, right_ or two_.