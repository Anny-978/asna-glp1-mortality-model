"""Model specifications, repeated stratified cross-validation and the final fit."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
N_SPLITS, N_REPEATS = 5, 3

# Final model: 7 predictors.
BASE_NUMERIC = ["age", "bmi", "smoker", "male", "glp1", "glp1_years"]
BASE_CATEGORICAL = ["health"]


@dataclass
class Spec:
    name: str
    numeric: list
    categorical: list = field(default_factory=list)
    kind: str = "logreg"  # "logreg", "gb" or "blend"

    @property
    def features(self):
        return self.numeric + self.categorical


def make_logreg(spec: Spec):
    transformers = [("num", StandardScaler(), spec.numeric)]
    if spec.categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), spec.categorical))
    return make_pipeline(ColumnTransformer(transformers),
                         LogisticRegression(C=1.0, max_iter=2000))


def make_gb():
    # Kept shallow and heavily regularised: there are only 162 deaths to learn from.
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=50,
        l2_regularization=1.0, categorical_features="from_dtype", random_state=SEED,
    )


def _gb_frame(X: pd.DataFrame, categorical: list) -> pd.DataFrame:
    X = X.copy()
    for col in categorical:
        X[col] = X[col].astype(str).astype("category")
    return X


def _fit_predict(spec: Spec, X_tr, y_tr, X_va):
    if spec.kind == "logreg":
        return make_logreg(spec).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    gb_cols = spec.features
    gb = make_gb().fit(_gb_frame(X_tr[gb_cols], spec.categorical), y_tr)
    p_gb = gb.predict_proba(_gb_frame(X_va[gb_cols], spec.categorical))[:, 1]
    if spec.kind == "gb":
        return p_gb
    p_lr = make_logreg(Spec("lr", BASE_NUMERIC, BASE_CATEGORICAL)).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    return (p_lr + p_gb) / 2  # blend


def cross_validate(spec: Spec, df: pd.DataFrame, y: pd.Series):
    """Score a spec with 5-fold stratified CV repeated 3 times.

    Returns per-fold AUC / log loss and the out-of-fold predictions from the first repeat.
    """
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    aucs, losses = [], []
    oof = np.zeros(len(y))
    for i, (tr, va) in enumerate(cv.split(df, y)):
        p = _fit_predict(spec, df.iloc[tr], y.iloc[tr], df.iloc[va])
        aucs.append(roc_auc_score(y.iloc[va], p))
        losses.append(log_loss(y.iloc[va], p, labels=[0, 1]))
        if i < N_SPLITS:
            oof[va] = p
    return np.array(aucs), np.array(losses), oof


def baseline_logloss(y: pd.Series) -> float:
    """Log loss of a model that gives everyone the average death rate (same CV folds)."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    losses = [log_loss(y.iloc[va], np.full(len(va), y.iloc[tr].mean()), labels=[0, 1])
              for tr, va in cv.split(np.zeros(len(y)), y)]
    return float(np.mean(losses))


def candidate_specs():
    base = Spec("Final model (7 predictors)", BASE_NUMERIC, BASE_CATEGORICAL)
    no_bmi = [c for c in BASE_NUMERIC if c != "bmi"]
    return [
        Spec("Health status only", [], ["health"]),
        Spec("Age + health", ["age"], ["health"]),
        base,
        Spec("+ face amount", BASE_NUMERIC + ["face_amount"], BASE_CATEGORICAL),
        Spec("+ region", BASE_NUMERIC, BASE_CATEGORICAL + ["region"]),
        Spec("+ face amount + region", BASE_NUMERIC + ["face_amount"], BASE_CATEGORICAL + ["region"]),
        Spec("BMI as categories", no_bmi, BASE_CATEGORICAL + ["bmi_band"]),
        Spec("+ obesity flags", BASE_NUMERIC + ["obese", "severe_obese"], BASE_CATEGORICAL),
        Spec("+ BMI x GLP-1", BASE_NUMERIC + ["bmi_x_glp1"], BASE_CATEGORICAL),
        Spec("+ age x health", BASE_NUMERIC + ["age_x_health"], BASE_CATEGORICAL),
        Spec("Gradient boosting", BASE_NUMERIC, BASE_CATEGORICAL, kind="gb"),
        Spec("Blend (logreg + boosting)", BASE_NUMERIC, BASE_CATEGORICAL, kind="blend"),
    ]


def fit_final(train: pd.DataFrame, y: pd.Series):
    spec = Spec("final", BASE_NUMERIC, BASE_CATEGORICAL)
    model = make_logreg(spec).fit(train[spec.features], y)
    names = [n.split("__", 1)[1] for n in model[0].get_feature_names_out()]
    coefs = pd.Series(model[-1].coef_[0], index=names).sort_values()
    return model, spec, coefs
