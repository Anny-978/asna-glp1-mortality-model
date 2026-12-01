"""Figures saved to results/figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

BLUE, ORANGE, GREY = "#3b6ea5", "#e08a3c", "#8c8c8c"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def bar_rates(table, title, xlabel, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(table.index.astype(str), table["rate_pct"], color=BLUE)
    for b, n in zip(bars, table["deaths"]):
        ax.annotate(f"{b.get_height():.1f}%\n({n} deaths)", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("5-year death rate (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.set_ylim(0, table["rate_pct"].max() * 1.3)
    _save(fig, path)


def glp1_confounding(within, raw, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 2.2]})
    axes[0].bar(raw.index, raw["rate_pct"], color=[ORANGE if "user" in i.lower() and "non" not in i.lower() else BLUE
                                                   for i in raw.index])
    axes[0].set_title("Raw death rate")
    axes[0].set_ylabel("5-year death rate (%)")

    x = np.arange(len(within.index))
    w = 0.38
    axes[1].bar(x - w / 2, within["Non-user"], w, label="Non-user", color=BLUE)
    axes[1].bar(x + w / 2, within["GLP-1 user"], w, label="GLP-1 user", color=ORANGE)
    axes[1].set_xticks(x, within.index.astype(str))
    axes[1].set_title("Within the same health status")
    axes[1].set_xlabel("Health status")
    axes[1].legend(frameon=False)
    fig.suptitle("GLP-1 users look riskier overall, but not within health groups", fontsize=11)
    _save(fig, path)


def model_comparison(results, baseline, path):
    r = results.sort_values("AUC")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    colors = [ORANGE if "Final" in n else BLUE for n in r.index]
    axes[0].barh(r.index, r["AUC"], xerr=r["AUC sd"], color=colors, capsize=2)
    axes[0].set_xlim(0.75, 0.9)
    axes[0].set_xlabel("AUC (higher is better)")
    axes[1].barh(r.index, r["Log loss"], xerr=r["Log loss sd"], color=colors, capsize=2)
    axes[1].axvline(baseline, color=GREY, ls="--", label=f"Average-rate benchmark ({baseline:.3f})")
    axes[1].set_xlim(0.06, 0.086)
    axes[1].set_xlabel("Log loss (lower is better)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Model comparison: 5-fold stratified CV x 3 repeats (mean ± sd over 15 folds)", fontsize=11)
    _save(fig, path)


def roc(y, preds: dict, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    for (name, p), c in zip(preds.items(), [ORANGE, BLUE, GREY]):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ":", color=GREY)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (out-of-fold)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, path)


def calibration(y, p, path):
    frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    lim = max(frac.max(), mean_pred.max()) * 1.1
    ax.plot([0, lim], [0, lim], "--", color=GREY, label="Perfect calibration")
    ax.plot(mean_pred, frac, "o-", color=ORANGE, label="Final model (deciles of risk)")
    ax.set_xlabel("Predicted death probability")
    ax.set_ylabel("Actual death rate")
    ax.set_title("Calibration (out-of-fold)")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


LABELS = {"age": "Age", "bmi": "BMI", "smoker": "Smoker", "male": "Male", "glp1": "GLP-1 user",
          "glp1_years": "GLP-1 duration", "health_Excellent": "Health: Excellent",
          "health_Good": "Health: Good", "health_Fair": "Health: Fair", "health_Poor": "Health: Poor"}


def coefficients(coefs, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    colors = [ORANGE if v > 0 else BLUE for v in coefs.values]
    ax.barh([LABELS.get(n, n) for n in coefs.index], coefs.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient (log-odds; numeric inputs standardised)")
    ax.set_title("Final logistic regression coefficients")
    _save(fig, path)


def test_distribution(p, train_rate, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(p * 100, bins=60, color=BLUE)
    ax.axvline(p.mean() * 100, color=ORANGE, label=f"Mean predicted {p.mean():.2%}")
    ax.axvline(train_rate * 100, color=GREY, ls="--", label=f"Train death rate {train_rate:.2%}")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted 5-year death probability (%)")
    ax.set_ylabel("Policyholders (log scale)")
    ax.set_title("Predicted risk on the 10,000 test policyholders")
    ax.legend(frameon=False)
    _save(fig, path)
