"""Loading and cleaning. One function cleans both train and test so they are treated identically."""
from pathlib import Path

import pandas as pd

RENAME = {
    "ID": "id", "Age": "age", "Sex": "sex", "Smoker Status": "smoker",
    "BMI": "bmi", "Health Status": "health", "GLP-1": "glp1",
    "GLP-1 Duration in Years": "glp1_years", "Province": "province",
    "Face Amount": "face_amount", "Death Flag": "death_flag", "Usage": "usage",
}

# Provinces with very few policyholders are merged so the model is not fitting noise.
REGION = {
    "Yukon": "Territories", "Nunavut": "Territories", "Northwest Territories": "Territories",
    "Prince Edward Island": "Atlantic", "Newfoundland & Labrador": "Atlantic",
    "Nova Scotia": "Atlantic", "New Brunswick": "Atlantic",
}

HEALTH_ORDER = ["Excellent", "Good", "Fair", "Poor"]


def load_raw(data_dir: Path):
    # utf-8-sig removes the invisible Excel "byte order mark", otherwise the first column
    # would be read as "﻿ID" instead of "ID".
    train = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig")
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    return train, test


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Short column names, easier to type.
    df = df.rename(columns=lambda c: RENAME.get(c.strip(), c)).copy()

    # 2. Remove stray spaces around text values (e.g. " $750,000 ").
    for col in ["sex", "smoker", "health", "province", "face_amount"]:
        df[col] = df[col].astype(str).str.strip()

    # 3. Face amount: text -> number by deleting "$" and "," ([$,] matches either).
    df["face_amount"] = df["face_amount"].str.replace(r"[$,]", "", regex=True).astype(float)
    # 4. Blank duration occurs only for non-users, so it means "0 years on GLP-1".
    df["glp1_years"] = df["glp1_years"].fillna(0.0)
    # 5. Yes/no columns -> 1/0, because models need numbers.
    df["male"] = (df["sex"] == "M").astype(int)
    df["smoker"] = (df["smoker"] == "Yes").astype(int)
    # 6. Health status has a natural order: Excellent (0) -> Poor (3).
    df["health"] = pd.Categorical(df["health"], categories=HEALTH_ORDER, ordered=True)
    df["health_score"] = df["health"].cat.codes
    # 7. Merge tiny provinces (e.g. Yukon has ~10 people) into larger regions.
    df["region"] = df["province"].replace(REGION)

    # 8. Candidate engineered features (tested in the model comparison, not all kept).
    df["bmi_band"] = pd.cut(df["bmi"], bins=[0, 30, 35, 40, 100],
                            labels=["25-30", "30-35", "35-40", "40+"]).astype(str)
    df["obese"] = (df["bmi"] >= 30).astype(int)
    df["severe_obese"] = (df["bmi"] >= 40).astype(int)
    df["bmi_x_glp1"] = df["bmi"] * df["glp1"]
    df["age_x_health"] = df["age"] * df["health_score"]

    # 9. "Usage" in test is Kaggle's public/private leaderboard split, not a feature.
    return df.drop(columns=["usage"], errors="ignore")


def load_clean(data_dir: Path):
    train_raw, test_raw = load_raw(data_dir)
    train, test = clean(train_raw), clean(test_raw)

    # Stop immediately if cleaning went wrong, rather than finding out after training.
    assert train.drop(columns="death_flag").isna().sum().sum() == 0, "missing values left in train"
    assert test.isna().sum().sum() == 0, "missing values left in test"
    assert len(test) == len(test_raw), "test rows were lost"
    return train, test
