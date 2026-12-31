# ODIL for the Euler–Euler two-fluid model of gas–solid fluidized beds

**Optimizing a Discrete Loss (ODIL)** solver for the Euler–Euler two-fluid model (TFM) of gas–solid fluidized beds, with closures from the kinetic theory of granular flow (KTGF).

> **Status:** article in preparation. This repository gives an overview of the method, the code structure (section headings only) and preliminary results. The full code and the final results will be released after publication.

## Overview

ODIL treats the discretized governing equations as the unknowns of an optimization problem. At every time step, all grid values of the solids volume fraction, gas pressure and the gas and solids velocities are found together by minimizing a discrete loss, the sum of squared residuals of the finite-volume equations.

- **Model:** Euler–Euler two-fluid model; mass and momentum equations for the gas and solids phases; KTGF closures with an algebraic granular temperature, frictional stresses and a three-zone interphase drag model.
- **Discretization:** staggered marker-and-cell (MAC) grid with ghost cells, finite-volume fluxes with a smooth (differentiable) upwind selector, and backward-Euler time stepping.
- **Solver:** Newton's method with the exact sparse Jacobian, built by coloured forward-mode automatic differentiation in JAX and solved by sparse LU factorization. No pressure-correction (SIMPLE) step is used.
- **Test case:** turbulent fluidized bed of Gao et al. (2012): two-dimensional column 0.095 m × 1.0 m, glass beads of 139 µm, static bed height 0.204 m, superficial gas velocity 1.25 m/s. Results are compared with the experiments and with a conventional Euler–Euler CFD simulation (ANSYS Fluent).

## Repository structure

```
ODIL-Euler-Euler-Fluidized-Bed/
├── README.md
├── requirements.txt
├── run_case.py              # case set-up and run (section headings)
├── src/odil_tfm/
│   ├── config.py            # physical, closure and solver parameters
│   ├── grid.py              # staggered MAC grid, ghost cells, unknown vector
│   ├── operators.py         # upwind fluxes, interpolation, advection, Laplacian
│   ├── closures.py          # KTGF closures and drag model
│   ├── residuals.py         # discrete residuals and loss
│   ├── newton.py            # coloured Jacobian and Newton solver
│   └── solver.py            # time integration, snapshots, averages
├── analysis/
│   └── postprocess.py       # profiles, comparisons and figures
└── results/                 # preliminary results
```

## Preliminary results

These are early results from the first seconds of the runs. They are not the final results of the article.

**Axial voidage, early averaging window (3.1–4.1 s).** ODIL on the 20×100 and 40×200 grids compared with the experiment and the CFD simulation of Gao et al. (2012) and with Fluent CFD.

![Axial voidage](results/01_axial_voidage_initial_3-4s.png)

**Bottom pressure, bed pressure drop and solids inventory, 3–4.2 s.** The solids inventory varies by less than 0.015 kg m⁻² (about 0.005 %), showing mass conservation of the discrete solution.

![Pressure time series](results/02_bottom_pressure_time_series_3-4s.png)

**Solver behaviour.** Wall time per time step on the 40×200 grid and the distribution of Newton iterations per step on both grids.

![Newton iterations and wall time](results/03_newton_iterations_and_wall_time.png)

**Instantaneous solids volume fraction, 20×100 grid (t = 17.6–18.0 s).** Bubbles, a dense bottom zone and solids downflow near the walls.

![Instantaneous solid fraction](results/04_instantaneous_solid_fraction_20x100.png)

## Requirements

Python 3 with JAX, NumPy, SciPy and Matplotlib (see `requirements.txt`).

## Reference case

X. Gao, C. Wu, Y. Cheng, L. Wang, X. Li, Experimental and numerical investigation of solid behavior in a gas–solid turbulent fluidized bed, *Powder Technology* 228 (2012) 1–13. https://doi.org/10.1016/j.powtec.2012.04.025

## Author

Mahesh Nadda, Petroleum Conversion Research Center (PCRC), King Fahd University of Petroleum & Minerals (KFUPM), Dhahran, Saudi Arabia.

© Mahesh Nadda. All rights reserved until publication of the associated article.
