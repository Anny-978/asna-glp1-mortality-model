"""Run the full analysis: explore, validate candidate models, fit the final model, write results.

Usage:
    python run_analysis.py                 # expects data/train.csv and data/test.csv
    python run_analysis.py --data-dir PATH
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import plots
from src.data import load_clean
from src.explore import explore
from src.modeling import (BASE_CATEGORICAL, BASE_NUMERIC, N_REPEATS, N_SPLITS, Spec,
                          baseline_logloss, candidate_specs, cross_validate, fit_final)

ROOT = Path(__file__).resolve().parent


def md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [" ".join(map(str, c)) for c in df.columns]
    header = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for idx, row in zip(df.index, df.itertuples(index=False)):
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    results_dir = ROOT / "results"
    fig_dir = results_dir / "figures"
    out_dir = ROOT / "outputs"  # git-ignored: contains predictions keyed to competition IDs
    for d in (fig_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Data -------------------------------------------------------------------------------
    # Load both files and clean them with the same function (see src/data.py).
    # y is the target: 1 = died within 5 years. Only ~1.6% are 1s, an imbalanced target.
    train, test = load_clean(args.data_dir)
    y = train["death_flag"]
    print(f"train {train.shape}, test {test.shape}, deaths {y.sum()} ({y.mean():.2%})")

    # 2. Exploration ------------------------------------------------------------------------
    # Death rate by each risk factor, plus the GLP-1 check: users look riskier overall,
    # but they are also older/heavier/sicker, so we compare within health groups.
    t = explore(train)
    plots.bar_rates(t["age"], "Death rate rises steeply with age", "Age band", fig_dir / "death_rate_by_age.png")
    plots.bar_rates(t["health"], "Death rate by self-reported health status", "Health status",
                    fig_dir / "death_rate_by_health.png")
    plots.bar_rates(t["bmi"], "Death rate by BMI band", "BMI", fig_dir / "death_rate_by_bmi.png")
    plots.glp1_confounding(t["glp1_within_health"], t["glp1"], fig_dir / "glp1_confounding.png")

    # 3. Model comparison -------------------------------------------------------------------
    # Benchmark first: predict the average death rate for everyone. A real model must beat it.
    baseline = baseline_logloss(y)

    # Score every candidate on the same CV folds. AUC = ranking ability (higher is better),
    # log loss = accuracy of the probabilities (lower is better). oof holds out-of-fold
    # predictions (each row predicted by a model that never saw it), used for ROC/calibration.
    rows, oof = {}, {}
    for spec in candidate_specs():
        aucs, losses, p = cross_validate(spec, train, y)
        rows[spec.name] = {"Predictors": len(spec.features) if spec.kind == "logreg" else "-",
                           "AUC": aucs.mean(), "AUC sd": aucs.std(),
                           "Log loss": losses.mean(), "Log loss sd": losses.std()}
        oof[spec.name] = p
        print(f"{spec.name:<30} AUC {aucs.mean():.4f}  log loss {losses.mean():.5f}")
    results = pd.DataFrame(rows).T
    for c in ["AUC", "AUC sd", "Log loss", "Log loss sd"]:
        results[c] = results[c].astype(float)

    # Add-one test: does adding face amount or region to the final model help?
    # Negative Δ AUC and positive Δ log loss mean the variable makes things worse -> drop it.
    final_name = "Final model (7 predictors)"
    final = results.loc[final_name]
    add_one = pd.DataFrame({
        "Δ AUC": results.loc[["+ face amount", "+ region"], "AUC"] - final["AUC"],
        "Δ log loss": results.loc[["+ face amount", "+ region"], "Log loss"] - final["Log loss"],
    })

    plots.model_comparison(results, baseline, fig_dir / "model_comparison.png")
    plots.roc(y, {final_name: oof[final_name], "Gradient boosting": oof["Gradient boosting"],
                  "Health status only": oof["Health status only"]}, fig_dir / "roc_curve.png")
    # Calibration check: within each decile of predicted risk, does predicted ≈ actual death rate?
    plots.calibration(y, oof[final_name], fig_dir / "calibration.png")

    # 4. Final model ------------------------------------------------------------------------
    # CV was only for choosing the model. Now retrain on ALL of train so it sees all 162 deaths.
    # Coefficients: positive = raises death risk, negative = lowers it. Inputs are standardised,
    # so sizes are comparable. A near-zero GLP-1 coefficient = no harm once we adjust for risk.
    model, spec, coefs = fit_final(train, y)
    plots.coefficients(coefs, fig_dir / "coefficients.png")

    # Convert to odds ratios per real unit (e.g. per extra year of age): exp(coef / std dev).
    scale = pd.Series(model[0].named_transformers_["num"].scale_, index=BASE_NUMERIC)
    odds = pd.DataFrame({"coef (standardised)": coefs})
    # Odds ratios only for numeric/binary inputs; health is one-hot without a reference level,
    # so its coefficients are only meaningful relative to each other.
    odds["odds ratio per unit"] = [round(float(np.exp(coefs[n] / scale[n])), 3) if n in scale else "-"
                                   for n in coefs.index]
    odds["unit"] = [{"age": "+1 year", "bmi": "+1 BMI point", "glp1_years": "+1 year on GLP-1",
                     "smoker": "smoker vs not", "male": "male vs female", "glp1": "user vs non-user"}
                    .get(n, "health level (compare levels with each other)") for n in coefs.index]

    # Predict test: column 1 of predict_proba = probability of death. The mean should be close
    # to the train death rate (~1.6%); if not, something went wrong.
    pred = model.predict_proba(test[spec.features])[:, 1]
    pd.DataFrame({"ID": test["id"], "Death Flag": pred}).to_csv(out_dir / "submission.csv", index=False)
    plots.test_distribution(pred, y.mean(), fig_dir / "test_predictions_distribution.png")

    # 5. Write results ----------------------------------------------------------------------
    # Headline numbers -> results/summary.json; every table -> results/metrics.md.
    summary = {
        "n_train": int(len(train)), "n_test": int(len(test)), "deaths": int(y.sum()),
        "death_rate": round(float(y.mean()), 4),
        "cv": f"{N_SPLITS}-fold stratified, repeated {N_REPEATS}x",
        "final_features": BASE_NUMERIC + BASE_CATEGORICAL,
        "final_auc": round(float(final["AUC"]), 4), "final_log_loss": round(float(final["Log loss"]), 5),
        "baseline_log_loss": round(baseline, 5),
        "glp1_coefficient": round(float(coefs["glp1"]), 4),
        "test_mean_prediction": round(float(pred.mean()), 4),
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    r = results.copy()
    r[["AUC", "AUC sd"]] = r[["AUC", "AUC sd"]].round(4)
    r[["Log loss", "Log loss sd"]] = r[["Log loss", "Log loss sd"]].round(5)
    sections = [
        "# Results\n\nGenerated by `python run_analysis.py`. Do not edit by hand.\n",
        f"Training data: {len(train):,} policyholders, {y.sum()} deaths ({y.mean():.2%}). "
        f"Validation: {N_SPLITS}-fold stratified CV repeated {N_REPEATS} times (15 folds).\n",
        "## Model comparison\n", md_table(r),
        f"\nBenchmark (everyone gets the average death rate): log loss **{baseline:.5f}**.\n",
        "## Add-one test (relative to the final model)\n",
        md_table(add_one.round(5)),
        "\nBoth variables lower AUC and raise log loss, so they were dropped.\n",
        "## Final model coefficients\n", md_table(odds.round({"coef (standardised)": 4})),
        "\n## Death rates by risk factor\n",
        "### Age\n", md_table(t["age"]), "\n### Health status\n", md_table(t["health"]),
        "\n### BMI\n", md_table(t["bmi"]), "\n### Smoking\n", md_table(t["smoker"]),
        "\n### Sex\n", md_table(t["sex"]),
        "\n## GLP-1 confounding\n", "### Raw death rate\n", md_table(t["glp1"]),
        "\n### Profile of users vs non-users (means)\n", md_table(t["glp1_profile"]),
        "\n### Health status mix (% of each group)\n", md_table(t["glp1_health_mix"]),
        "\n### Death rate (%) within each health status\n", md_table(t["glp1_within_health"]),
        f"\n## Test predictions\n\nMean predicted 5-year death probability on the 10,000 test "
        f"policyholders: **{pred.mean():.2%}** (train death rate {y.mean():.2%}).\n",
    ]
    (results_dir / "metrics.md").write_text("\n".join(sections))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
