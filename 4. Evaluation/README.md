# Evaluation: parameter estimation for candidate SEFs

`pure_sedf_nnls_refit_per_animal_fung.py` fits a selected strain-energy function (SEF) to each specimen's biaxial stress data. 

## Method

For each specimen and candidate equation, Latin hypercube sampling explores nonlinear recruitment, fiber-angle, dispersion, and exponential-curvature parameters. Each nonlinear candidate defines a stress-basis matrix; weighted nonnegative least squares (NNLS) determines its linear coefficients. The best candidate can then initialize bounded L-BFGS-B refinement, with NNLS solved again at each nonlinear evaluation. This uses NumPy/SciPy and does not retrain a neural network.

## Stress convention (`--stress_mode`)

The default, `cauchy`, matches the training script's `--stress_mode cauchy`: each design column is
the thin-wall incompressible Cauchy stress of one term, `lambda_theta dpsi_j/dlambda_theta` (PD rows)
or `lambda_z dpsi_j/dlambda_z` (FL rows), with `lambda_r = 1/(lambda_theta lambda_z)` and the full
derivative through dispersion and recruitment (central differences in stretch). No stress scale is
applied, so the fitted coefficients are in kPa and the fitted W can be used directly in a
finite-element solver. The recruitment onset shift and per-curve offsets are switched off (with a
warning if the training run used them). `--validate_original_terms` rebuilds the trained network's
stress from `active_terms.csv` with the same columns, as a consistency check.

`--stress_mode legacy` keeps the original columns `2 dpsi_j/dC_ii` scaled by `theta_max` / `z_max`;
use it only with fits trained in legacy mode.

## Required inputs

- `--animal_root`: a saved CANN results folder or a root containing specimen results. Keep `metrics.txt`, `learned_recruitment.csv`, `final_equation.txt`, and `trained_weights.txt` together, plus `learned_curve_offsets.csv` when available.
- `--ranked_terms`: a candidate-equation CSV with `group`, `inv`, and `term` columns. `--ks` controls the number of terms selected; ranking uses `rank_robust`, then `robust_score`, or otherwise row order. To evaluate one complete equation, supply only its terms and set `--ks` to its term count.
- The original experimental workbook, located through `sample_file` in `metrics.txt`. Excel loading calculates mid-wall stretch. See the [sample data README](<../1.%20Sample%20data%20and%20pre-processing/README.md>) for workbook structure.

**Excel setup:** the script reads `input_mode: excel` and `sample_file` from the `HYPERPARAMETERS` section of each specimen's `metrics.txt`; the training script writes both. Use an absolute workbook path or run from the repository root when the recorded path is relative. Results from older training runs without `input_mode` fall back to the legacy clean-CSV loader, so add `input_mode: excel` to those by hand.

Use Python 3.10 or later with NumPy, pandas, SciPy, and openpyxl; matplotlib is needed for plots. The training environment file has older version pins and has not been validated for this evaluation script.

## Example

Run from the repository root. Replace `path/to/...` with existing inputs and adjust `--ks 8` to the candidate's term count; fitted training results are not bundled with this script.

```bash
python "4. Evaluation/pure_sedf_nnls_refit_per_animal_fung.py" \
  --animal_root "path/to/training_results" \
  --ranked_terms "path/to/candidate_equation.csv" \
  --out_root "4. Evaluation/refit_results/candidate_01" \
  --ks 8 \
  --lhs_samples 4096 --lhs_seed 12345 \
  --lhs_recruitment_frac 0.20 --lhs_shape_frac 0.50 \
  --lhs_tau_frac 0.50 --lhs_kappa_delta 0.05 --lhs_angle_deg 15 \
  --exp_coeff_lo 1e-4 --exp_coeff_hi 5.0 \
  --exp_coeff_invariants I4el I4smc \
  --lhs_objective weighted_RMSE \
  --refine_top_k 1 --refine_method L-BFGS-B --refine_maxiter 100 \
  --make_plots
```

`--lhs_samples 4096` evaluates the trained baseline plus 4095 LHS vectors. `I4el` and `I4smc` identify the axial and circumferential curvature contributions. Recruitment, shape, and dispersion bounds include the script's admissibility limits; angles use the trained value ±15° without additional angle-specific clipping. Upper recruitment stretches are adjusted after sampling to remain above lower recruitment stretches. These are the bounds qualifications discussed for this script.

### Equation 24 ("plain cubic", tied diagonal families)

`4. Evaluation/candidate_equations/proposed_vein_equation_terms_eq24.csv` holds the final
selected equation: isotropic `I1`/`I2` terms, a cubic circumferential term (`I4smc`), a cubic
diagonal-fiber pair (`I4f`/`I4s`) that shares one coefficient, an exponential-linear axial term
(`I4el`), an exponential-linear coupling term (`I8fs`), and the `E_theta * E_z` strain-coupling
term — seven independent linear coefficients across eight energy contributions. `--ks 8` selects
all eight terms. `--pair_diagonal_families` ties the two diagonal-fiber terms to one shared
coefficient and opposite-signed fiber angle, matching the paired `cd` in the equation.
`--no_recruit_families el` fits the axial term directly on `I4el` rather than a recruited
invariant. `--stress_mode cauchy` (the default) gives linear coefficients directly in kPa.

```bash
python "4. Evaluation/pure_sedf_nnls_refit_per_animal_fung.py" \
  --animal_root "path/to/training_results" \
  --ranked_terms "4. Evaluation/candidate_equations/proposed_vein_equation_terms_eq24.csv" \
  --out_root "4. Evaluation/refit_results/eq24" \
  --ks 8 \
  --lhs_samples 256 --lhs_seed 12345 \
  --refine_top_k 5 --refine_method L-BFGS-B --refine_maxiter 100 \
  --stress_mode cauchy \
  --pair_diagonal_families --no_recruit_families el \
  --make_plots
```

## Outputs

| Output                                                | Contents                                                                                        |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Per-specimen `k<N>` folders                         | Fitted coefficients, fit metrics, stress predictions, and equation reports for each term count. |
| `lhs_candidate_metrics.csv`, `polish_records.csv` | Sampling results and local-refinement records when generated.                                   |
| `selected_nonlinear_parameters.json`                | Selected nonlinear parameters, terms, coefficients, and stress scales.                          |
| `pure_nnls_summary_all_animals.csv`                 | Combined fit statistics across specimens and term counts.                                       |
| Fit figures                                           | Stress-stretch plots when `--make_plots` is enabled.                                          |

Use a separate `--out_root` for each candidate equation. `selected_nonlinear_parameters.json` and `final_equation_pure_nnls.txt` record the `stress_mode`; in `cauchy` mode the stored stress scales are 1 and the coefficients are in kPa.
