# Focused H1-H5 follow-up

## What ran

- Completed all **864/864** unique configurations in the expanded focused manifest.
- H1, H3, and H5 use **18 paired seeds**: the original six plus twelve new seeds (`101, 107, 113, 127, 131, 149, 157, 163, 167, 173, 179, 181`). H2/H4 uses the twelve new seeds.
- Hyperparameters were selected using validation outcomes; test metrics were outcomes only.
- Paired confidence intervals and sign-flip tests were computed, with Holm correction in the prespecified comparison families.

## Findings

### H1 — escape and final quality

- No productive-exit probability comparison against SGD was significant after Holm correction.
- **Six of 35** test-loss comparisons were significant after correction; each was an SGLD setting with higher test loss than SGD:
  - Smooth saddle, temperatures `0.001` and `0.01`.
  - Nonsmooth `c=0`, temperature `0.01`.
  - Robust phase retrieval, temperatures `0.0001`, `0.001`, and `0.01`.
- For example, phase retrieval at temperature `0.001` had paired difference **+0.00417** (95% CI **[+0.00351, +0.00489]**, Holm `p=0.00099`); positive means higher test loss for SGLD.
- Exploratory exit-rate/test-loss associations were not significant after correction in any of the five study families. This does not establish that escape and final quality are unrelated.

### H2/H4 — anisotropic control on ReLU

- Compared SGD, isotropic trace-matched noise, and rank-1 anisotropic noise at widths 4, 8, and 16 (parameter dimensions **29, 57, 113**) and batch sizes **4, 16**, on twelve new seeds.
- None of the **36** paired method comparisons or either prespecified covariance-fraction association was significant after correction.
- H4 displacement slope over log parameter dimension: mean **0.00255**, 95% CI **[-0.01731, +0.02154]**, exact sign-flip `p=0.810`.
- No phase-retrieval H2/H4 claim is made: the initialization preflight found no negative eigenvalue in 18 train-only checks.

### H3 — early-high, late-low temperature schedule

- Compared the equal-energy schedule with fixed-temperature SGLD over **18 paired seeds**.
- The schedule reduced test loss after Holm correction on:
  - Smooth saddle: **-2.28e-5** (95% CI **[-3.66e-5, -1.27e-5]**, Holm `p=0.00085`).
  - Robust phase retrieval: **-5.79e-5** (95% CI **[-8.77e-5, -2.93e-5]**, Holm `p=0.00464`).
  - ReLU: **-0.00303** (95% CI **[-0.00462, -0.00151]**, Holm `p=0.00464`).
- Neither nonsmooth 2D result was significant. Productive-exit probability differences were zero across all five study families.

### H5 — transfer rho across batch sizes

- Compared validation-selected rho transfer with the SGLD transfer comparator, with **18 paired seeds** in each of five study families.
- No transfer contrast was significant after Holm correction. Treat the observed differences as inconclusive, not as evidence of equivalence.

## Execution and cost audit

- **864/864** runs completed; all terminated at the step limit. No missing or duplicate configuration hashes.
- Component cost: **2,106,000 train + 0 calibration + 506,580 diagnostics = 2,612,580 total**.
- Cost arithmetic errors: **0**. Test-selection policy violations: **0**.
- The separate calibration audit verifies that validation candidate outcomes are reconstructed from already-counted primary-series runs; they are not additional calibration evaluations.
- Runs share Git commit `bcf6d816d9169f516d82c45195efac2a93eb6c89`, but the original worktree was dirty and had two aggregate source fingerprints (432 records each).
- A separate **864-run** focused rerun used one frozen per-file-hashed source tree. Its metrics, termination records, and all **5,184 checkpoints** match the original focused outputs exactly; there were zero mismatches. The rerun cost was 2,612,580 additional component evaluations and is not an independent statistical sample.

## Limitations

H2/H4 has twelve new seeds and is limited to one ReLU benchmark with a rank-1 direction estimated at initialization. The initialization preflight does not establish that phase retrieval can never have negative curvature later. Ablations have eight seeds per condition. Nonsignificant comparisons are inconclusive, and the H1 exit-quality association is exploratory rather than causal.

The machine-readable paired results and run-level audit are in [`focused_hypothesis_report.json`](./focused_hypothesis_report.json). Calibration and source-cohort checks are in [`calibration_accounting_audit.json`](../seed_expansion/calibration_accounting_audit.json) and [`source_cohort_audit.json`](../seed_expansion/source_cohort_audit.json); frozen-rerun equivalence is in [`rerun_completion_audit.json`](../frozen_rerun/rerun_completion_audit.json).
