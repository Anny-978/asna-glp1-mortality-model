# GLP-1 & 5-Year Mortality: ASNA 2026 Case Competition

Predicting the probability that a life-insurance policyholder dies within five years, and testing whether GLP-1 medication use changes that risk.

This was our entry for the ASNA 2026 Case Competition. The client was a fictional Canadian life insurer, Green Crest Life. The final model is a logistic regression with 7 predictors. It reaches **AUC 0.869** and **log loss 0.0667**. A model that gives everyone the average death rate has a log loss of 0.0829. The model's predicted probabilities also match observed death rates across risk deciles.

![Model comparison](results/figures/model_comparison.png)

## Key findings

| | |
|---|---|
| **Age is the dominant driver** | 5-year death rate is 0% at ages 18–30, 0.1% at 31–40, 2.4% at 51–60 and 7.3% at 61–74. |
| **Health status is next** | The rate goes from 0% (Excellent) to 0.6% (Good), 4.5% (Fair) and 12.5% (Poor). |
| **Smoking and BMI matter** | Smokers: 2.6% vs 1.5%. BMI 25–30: 0.9% vs about 2.4% above 35. Much of the BMI effect overlaps with health status. |
| **GLP-1 is confounded** | Users look riskier overall (1.95% vs 1.52%). However, users are older, heavier and in worse health: 31% of users report Fair health vs 20% of non-users. Within the same health group, users do as well or better (Poor: 9.8% vs 14.3%; Good: 0.2% vs 0.7%; Fair: about equal). After adjusting for other factors, the GLP-1 coefficient is near zero and slightly protective (odds ratio 0.91). Deaths among users are few (45), so this is suggestive rather than conclusive. |

![GLP-1 confounding](results/figures/glp1_confounding.png)

<p float="left">
  <img src="results/figures/death_rate_by_age.png" width="49%" />
  <img src="results/figures/death_rate_by_health.png" width="49%" />
</p>

## Approach

1. **Cleaning.** One function cleans both train and test, so they are handled the same way:
   - Stray spaces are trimmed.
   - Face amount is converted from text (`" $750,000 "`) to a number.
   - Blank GLP-1 durations are set to 0. These blanks occur only for non-users.
   - Health status is ordered from Excellent to Poor.
   - Provinces with very few policyholders are merged into *Atlantic* and *Territories*.
2. **Validation.** Only 162 of 10,000 policyholders died (1.6%). Models are scored with **stratified 5-fold cross-validation repeated 3 times** (15 folds), so each fold keeps the same death rate and the estimates are stable. Scores are **AUC** (ranking ability) and **log loss** (accuracy of the probabilities).
3. **Feature selection.** An add-one test checked face amount and region against the 7-predictor model. Both *lowered* AUC and *raised* log loss, so both were dropped:

   | Added variable | Δ AUC | Δ log loss |
   |---|---|---|
   | Face amount | −0.0008 | +0.0001 |
   | Region | −0.0028 | +0.0004 |

4. **Final model.** Logistic regression on **age, BMI, smoker status, sex, health status, GLP-1 use and GLP-1 duration**. It adjusts for all risk factors at once, which raw comparisons cannot do given the GLP-1 confounding, and its coefficients are easy to interpret.
5. **Alternatives tested.** None beat the final model:
   - BMI categories
   - Obesity flags
   - BMI × GLP-1 and age × health interactions
   - Gradient boosting (AUC 0.858)
   - A logistic regression + boosting blend (AUC 0.867)

   A health-only model reaches just AUC 0.811, so age and the other factors are essential. An age + health model scores about the same as the full model. The remaining predictors are kept because they answer the client's questions: GLP-1, smoking and BMI.

| Model | AUC | Log loss |
|---|---|---|
| Health status only | 0.811 | 0.0704 |
| **Final model (7 predictors)** | **0.869** | **0.0667** |
| + face amount + region | 0.865 | 0.0672 |
| Gradient boosting | 0.858 | 0.0682 |
| Blend (logreg + boosting) | 0.867 | 0.0669 |
| *Average-rate benchmark* | – | *0.0829* |

Full tables, including every model, coefficients and odds ratios, are in [`results/metrics.md`](results/metrics.md).

<p float="left">
  <img src="results/figures/calibration.png" width="32%" />
  <img src="results/figures/roc_curve.png" width="32%" />
  <img src="results/figures/coefficients.png" width="32%" />
</p>

## Repository structure

```
├── run_analysis.py        # entry point: runs everything and writes results/
├── src/
│   ├── data.py            # loading, cleaning, engineered candidate features
│   ├── explore.py         # death-rate tables and GLP-1 confounding check
│   ├── modeling.py        # model specs, repeated stratified CV, final fit
│   └── plots.py           # figures
├── results/
│   ├── metrics.md         # all tables (generated)
│   ├── summary.json       # headline numbers (generated)
│   └── figures/           # all charts (generated)
└── data/                  # put train.csv and test.csv here (not committed)
```

## Reproduce

The competition data is not included in this repository. Place `train.csv` and `test.csv` in `data/`, then:

```bash
pip install -r requirements.txt
python run_analysis.py
```

In VS Code, open the folder and press **F5**. The *Run analysis* configuration is included. The run takes about a minute and regenerates everything in `results/`. Test-set predictions are written to `outputs/submission.csv`, which is git-ignored.

Tools: Python 3.9, pandas, scikit-learn, matplotlib.
