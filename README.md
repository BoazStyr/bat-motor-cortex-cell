Code accompanying: Styr et al. (2026). Cell. "Motor Cortical Population Dynamics During Natural Dexterous Flight"

Code accompanying: Styr et al. (2026). Cell. "Motor Cortical Population Dynamics During Natural Dexterous Flight"

Each script implements one analysis from the Methods, on a single example flight path/session. All scripts assume the required input variables (documented in a header comment at the top of each file) are already loaded into the workspace, and none perform plotting — each returns a `results` struct with the values reported in the corresponding figure.

## Scripts

- **`SVM_wbg_decoding.m`** — Multiclass SVM decoding of wingbeat kinematic group from population activity, with 5-fold cross-validation and label-permutation testing (confusion matrix, band accuracy).
- **`GLM_wbg.m`** — Poisson GLM predicting single-unit spike counts from kinematic features, with collinearity pruning, elastic net feature selection, cross-validated pseudo-R², and coefficient participation ratio.
- **`cos_sim_decay_wbg_lag.m`** — Decay of population activity pattern similarity (cosine similarity) as a function of wingbeat lag within a flight.
- **`cross_path_wb_phase_decoding.m`** — OLS decoding of wingbeat phase (sine/cosine) trained on one flight path and tested on another, normalized to within-path decoding as a noise ceiling.
- **`dim_analysis_PCA_PR.m`** — PCA-based dimensionality of population activity within the wingbeat cycle (EV90, participation ratio, extended participation ratio).
- **`PCA_noise_model.m`** — Flight-subsampling noise model for EV90, fit with an exponential decay to estimate asymptotic dimensionality.
- **`FFratio_dim_sweep.m`** — EV90 recomputed while sweeping the unit consistency threshold (FFth), to test whether the most consistent units are also the most redundant.

## Requirements

MATLAB with the Statistics and Machine Learning Toolbox.