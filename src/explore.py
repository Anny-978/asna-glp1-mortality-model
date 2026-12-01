"""Exploratory tables: death rates by risk factor and the GLP-1 confounding check."""
import pandas as pd

AGE_BINS = [17, 30, 40, 50, 60, 75]
AGE_LABELS = ["18-30", "31-40", "41-50", "51-60", "61-74"]


def death_rate(df: pd.DataFrame, col: str) -> pd.DataFrame:
    # Group rows by `col`; death_flag is 0/1, so its mean in each group is the death rate.
    out = df.groupby(col, observed=True)["death_flag"].agg(people="count", deaths="sum", rate="mean")
    out["rate_pct"] = (out.pop("rate") * 100).round(2)
    return out


def explore(train: pd.DataFrame) -> dict:
    # Age is continuous, so cut it into bands (otherwise we'd get one row per age).
    t = train.copy()
    t["age_band"] = pd.cut(t["age"], bins=AGE_BINS, labels=AGE_LABELS)
    t["glp1_user"] = t["glp1"].map({0: "Non-user", 1: "GLP-1 user"})
    t["smoker_status"] = t["smoker"].map({0: "Non-smoker", 1: "Smoker"})

    tables = {
        "age": death_rate(t, "age_band"),
        "health": death_rate(t, "health"),
        "bmi": death_rate(t, "bmi_band"),
        "smoker": death_rate(t, "smoker_status"),
        "sex": death_rate(t, "sex"),
        "glp1": death_rate(t, "glp1_user"),
        # Who takes GLP-1? Users are older, heavier and sicker: doctors prescribe it to
        # higher-risk people, so raw rates mix "the drug" with "who gets the drug" (confounding).
        "glp1_profile": t.groupby("glp1_user")[["age", "bmi", "health_score"]].mean().round(2),
        "glp1_health_mix": pd.crosstab(t["health"], t["glp1_user"], normalize="columns").mul(100).round(1),
        # Fairer comparison: users vs non-users within the same health group.
        "glp1_within_health": pd.pivot_table(t, values="death_flag", index="health", columns="glp1_user",
                                             aggfunc="mean", observed=True).mul(100).round(2),
        "glp1_within_health_n": pd.pivot_table(t, values="death_flag", index="health", columns="glp1_user",
                                               aggfunc=["count", "sum"], observed=True),
    }
    return tables
