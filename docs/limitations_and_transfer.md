# Limitations and transfer boundaries

## Scope

The conclusions of this project apply only to the declared 2-D profiles,
synthetic robust phase-retrieval problem, small ReLU problem, oracle types,
parameter grids and component-cost budgets. The methods do not establish
universal superiority of SGD or SGLD.

## Saddle interpretation

The smooth quartic saddle is a formal smooth benchmark. The nonsmooth profiles
provide accepted active-manifold diagnostics, not certificates for arbitrary
ReLU iterates. ReLU saddle-like exits are diagnostic proxy events.

## Generalization

Test loss, recovery error and generalization gap are held-out measurements.
Validation data are the only dataset permitted for calibration and hyperparameter
selection. Test data must not be reused for selection.

## Cost and censoring

The primary resource is the component-oracle count. Calibration and diagnostics
must be added to the total component budget. Step-limit, component-budget,
nonfinite-state and technical-failure endings are censored observations and must
not be reported as unsuccessful escape or ordinary convergence.

## Transfer

Observed transfer between batch sizes is limited to the declared tasks and grids.
The rho transfer rule is a diagnostic scaling, not a guarantee of transfer
quality. Temperature chosen for one batch size should not be interpreted as
optimal for another task or dimension.

## Statistical interpretation

Repeated seeds are paired by initial state and configuration. Confidence
intervals describe the realized repeat design, not the full distribution of
arbitrary real-world datasets. Cohen dz, bootstrap intervals and Holm correction
do not remove selection bias or convert correlation into causation.
