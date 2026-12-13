# Who Delivers in the Zero-Emission Zone? Replication package

Code for the paper "Who Delivers in the Zero-Emission Zone? An Equilibrium
Analysis of Parcel Carrier Competition under Economies of Density" by
Nima Moradi (University of Leeds), manuscript submitted to the European
Journal of Operational Research.

This repository contains the scripts that produce every number, table, and
figure of the numerical study (Section 6), the finite-route check of
Section 4.4, the welfare-gradient check of Section 5.3, and the stylized
verification instances of Sections 4 and 5. No external data files are
needed: all inputs are the parameter values listed in Table 1 of the paper
and in Table 5 of the online supplement, and they are set in one place,
the `Params` block of `zez_model.py`.

## Requirements

- Python 3.11 or later, NumPy. SciPy is needed only for the scripts of
  Sections 4 and 5 (`stage3_verify*.py`, `stage2_verify.py`,
  `sec5_verify.py`, `sec5b_verify.py`, `check_feedback.py`,
  `path_scan*.py`).
- Versions used for the reported results: Python 3.13.18 and NumPy 2.5.3
  for the Section 6 scripts; Python 3.11.15, NumPy 2.4.4, and SciPy 1.17.1
  for the scripts of Sections 4 and 5.
- No random numbers are used except in the multi-start searches, which are
  seeded.

## How to run

Install the two libraries (`pip install -r requirements.txt`), then run the
scripts from the root of the repository, in this order. Each one prints a
text log and writes a JSON record to `out/`.

```
python3 sec6_baseline.py   > logs/out_baseline.log
python3 sec6_policy.py     > logs/out_policy.log
python3 sec6_robust.py     > logs/out_robust.log
python3 sec4_mintour.py    > logs/out_mintour.log
python3 sec5c_gradient.py  > logs/out_gradient.log
python3 sec6_figdata.py figdata
```

`sec6_figdata.py` reads the JSON records and writes the data files that the
figures of the paper plot (`figdata/*.dat`). On a 2-core machine the baseline takes
about one minute, the policy script about six minutes, and the robustness
script about three minutes; the other two take seconds.

The logs and JSON records in this repository (`logs/`, `out/`) are the ones
from which the paper's numbers were taken. A rerun from a clean copy
reproduces the JSON records and the figure data files exactly; the logs
differ only in the elapsed-time stamps.

The scripts of Sections 4 and 5 are independent of the ones above and can
be run in any order, for example `python3 stage3_verify.py`. Each takes
between a few seconds and two minutes; their logs are in
`logs/out_<script>.log`.

## What each script produces

| Script | Computes | Reported in |
|---|---|---|
| `zez_geometry.py` | Exact disc geometry by quadrature: in-zone stem, annulus stem, in-zone leg, covering number of hubs, bike stem, feeder distance | Eq. (35); Supplement Table 6 |
| `zez_model.py` | Parameters (`Params`), cost coefficients, calibration of the attraction constants, stage-3 price equilibrium (markup fixed point verified by global best responses; best-response iteration for profiles with exit), nested-logit variant, stage-2 game on the full action set, welfare | used by all Section 6 scripts |
| `zez_run.py` | Radius sweeps, location of switching radii by bisection, multi-start searches, checks of the conditions of Theorems 1 and 2, radius decomposition | used by all Section 6 scripts |
| `sec6_baseline.py` | Calibration; no-policy technology game; mandate path on the full action set; exit margins; conditions of the theorems; concentration decomposition; premium decomposition | Sections 6.1 to 6.3; Tables 1 and 2; Figure 1(a); Supplement Tables 5 and 7 |
| `sec6_policy.py` | Welfare against the no-policy benchmark; break-even damage valuation; full-size van, adoption friction, capacity windows; architecture by van capacity; fee levels; comparison at common abatement | Sections 6.4 and 6.5; Table 3; Figures 1(b) and 2; Supplement Tables 8 and 9 |
| `sec6_robust.py` | 32 robustness variants | Section 6.6; Table 4; Supplement Table 11 |
| `sec4_mintour.py` | Finite-route correction (at least one tour per served area and day); thin-market experiment | Section 4.4; Table 2; Supplement Section 13.5 |
| `sec5c_gradient.py` | Terms of the welfare gradient against finite differences; frozen-response appraisal with exact geometry | Section 5.3; Supplement Table 10 |
| `sec6_figdata.py` | Data files for the figures | Figures 1 and 2 |
| `stage3_verify.py`, `stage3_verify2.py`, `check_feedback.py`, `path_scan.py`, `path_scan_all.py` | Stage-3 verification cases; Numerical example 1; aggregate scans | Section 4; Supplement Sections 8 and 9 |
| `stage2_verify.py` | Continuation matrix of Proposition 1; Numerical example 2 | Section 4.5; Supplement Section 10 |
| `sec5_verify.py`, `sec5b_verify.py` | Stylized instances of Section 5 | Supplement Sections 7 and 11 |

Table and section numbers refer to the manuscript and its online
supplement. The last table of the supplement gives the same map.

## Numerical conventions

- A global best response is a dense grid search over the price interval
  followed by four rounds of local grid refinement. No quasiconcavity is
  assumed.
- A stage-3 equilibrium without exit is the fixed point of the markup
  equation and is accepted only if no global best response improves on it
  by more than 1e-8. With exit, it is the limit of best-response iteration,
  to a price tolerance of 2e-7.
- Architecture equilibria are found by solving every profile of the stage-2
  action set and testing every unilateral deviation. Radii at which the
  equilibrium changes are refined by bisection to 1e-4 km.
- Welfare is in euro per potential parcel per day.

## Changing a parameter

Every script builds its scenarios from `Params()`. To run a variant, change
the field in the call, for example `Params(beta=1.16)` or
`Params(C_E=200)`; the attraction constants are recalibrated to the
baseline shares by `calibrate_alpha`.

## Repository layout

```
*.py        model, geometry, and experiment scripts (run from the root)
out/        JSON records written by the Section 6, 4.4, and 5.3 scripts
logs/       text logs of all scripts
figdata/    data files plotted in the figures of the paper
```

## Citation

Moradi, N. Who Delivers in the Zero-Emission Zone? An Equilibrium Analysis
of Parcel Carrier Competition under Economies of Density. Manuscript
submitted to the European Journal of Operational Research.

## Contact

Nima Moradi, Analytics, Technology and Operations Department, Leeds University Business School, 
University of Leeds, Leeds, LS2 9JT, United Kingdom. n.moradi@leeds.ac.uk
