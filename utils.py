"""
utils.py
Core data-loading, diagnostic-statistics, clustering, classification,
regression, and association-rule-mining helpers for the
Freeze-Dried Meal Service - Customer Segmentation & Demand Dashboard.
"""

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    r2_score, mean_absolute_error, mean_squared_error,
)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# 1. LOAD
# --------------------------------------------------------------------------

def load_raw(path_or_buffer):
    return pd.read_csv(path_or_buffer)


LIKERT_FEATURES = [
    "taste_importance", "price_importance", "shelf_life_importance",
    "hygiene_importance", "convenience_importance", "brand_trust_importance",
    "variety_importance", "speed_importance",
]
NUMERIC_FEATURES = ["age", "monthly_income_inr", "min_order_qty_kg"] + LIKERT_FEATURES
CATEGORICAL_FEATURES = ["segment", "gender", "occupation", "packaging_pref", "frequency_sending_food"]
ALL_CLASSIFICATION_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CLASSIFICATION_TARGET = "likely_to_use"

DISH_COLS = [c for c in [] ]  # populated dynamically in basket_columns()


def basket_columns(df, prefix_tuple=("dish_", "occasion_", "channel_")):
    return [c for c in df.columns if c.startswith(prefix_tuple)]


def prepare(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Light cleaning: fill soft missing values, derive binary target."""
    df = df_raw.copy()
    df["likely_to_use_binary"] = (df["likely_to_use"].astype(str).str.strip() == "Yes").astype(int)
    for col in ["locality", "household_size_bracket", "willing_pay_extra_speed"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
    return df


# --------------------------------------------------------------------------
# 2. DESCRIPTIVE / DIAGNOSTIC STATISTICS
# --------------------------------------------------------------------------

DESCRIPTIVE_NUMERIC_COLS = [
    "age", "monthly_income_inr", "min_order_qty_kg", "max_price_per_kg_inr",
    "monthly_spend_inr", "likelihood_to_use",
] + LIKERT_FEATURES


def descriptive_stats(df, cols=None):
    """Mean/median/std/min/max/skew for the chosen numeric columns."""
    cols = cols or DESCRIPTIVE_NUMERIC_COLS
    desc = df[cols].describe().T
    desc["skew"] = df[cols].skew()
    return desc.round(2)


def correlation_matrix(df, cols=None):
    cols = cols or DESCRIPTIVE_NUMERIC_COLS
    return df[cols].corr()


def top_correlations(corr_df, top_n=8, min_abs=0.05):
    """Flatten a correlation matrix to the top N strongest pairs (excluding
    self-pairs and duplicate mirror pairs), sorted by absolute strength."""
    pairs = []
    cols = corr_df.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_df.iloc[i, j]
            if pd.notna(r) and abs(r) >= min_abs:
                pairs.append((cols[i], cols[j], r))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    return pairs[:top_n]


def _strength_label(r):
    a = abs(r)
    if a >= 0.5:
        return "strong"
    if a >= 0.3:
        return "moderate"
    if a >= 0.1:
        return "weak"
    return "negligible"


def correlation_insight_sentences(pairs):
    """Plain-language sentences for a list of (var1, var2, r) tuples."""
    sentences = []
    for v1, v2, r in pairs:
        direction = "positive" if r > 0 else "negative"
        strength = _strength_label(r)
        sentences.append(
            f"**{v1}** and **{v2}** show a {strength} {direction} correlation (r = {r:.2f})."
        )
    return sentences


# --------------------------------------------------------------------------
# 3. DIAGNOSTIC STATISTICS (categorical vs target)
# --------------------------------------------------------------------------

def chi_square_test(df, cat_col, target_col="likely_to_use"):
    """Chi-square test of independence + Cramer's V for a categorical
    column vs the purchase-intent target. Returns crosstab + residuals."""
    ct = pd.crosstab(df[cat_col], df[target_col])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n = ct.values.sum()
    r, k = ct.shape
    denom = min(r - 1, k - 1) if min(r - 1, k - 1) > 0 else 1
    cramers_v = np.sqrt((chi2 / n) / denom)
    resid = ((ct - expected) / np.sqrt(expected)).round(2)
    return {"crosstab": ct, "chi2": chi2, "p_value": p, "dof": dof,
            "cramers_v": cramers_v, "std_residuals": resid}


def rate_table(df, group_col, target_col="likely_to_use_binary", min_count=5):
    """Likely-to-use rate per category vs overall rate, with deviation."""
    overall_rate = df[target_col].mean()
    g = df.groupby(group_col).agg(n=(target_col, "count"), positive=(target_col, "sum"))
    g["rate_%"] = (g["positive"] / g["n"] * 100).round(1)
    g["overall_rate_%"] = round(overall_rate * 100, 1)
    g["deviation_pts"] = (g["rate_%"] - g["overall_rate_%"]).round(1)
    g = g[g["n"] >= min_count].sort_values("deviation_pts", ascending=False)
    return g.reset_index()


def continuous_group_diff(df, numeric_col, target_col="likely_to_use"):
    a = df.loc[df[target_col] == "Yes", numeric_col].dropna()
    b = df.loc[df[target_col] == "No", numeric_col].dropna()
    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"yes_mean": a.mean(), "yes_median": a.median(),
            "no_mean": b.mean(), "no_median": b.median(),
            "u_stat": stat, "p_value": p}


# --------------------------------------------------------------------------
# 4. CLUSTERING (customer segmentation on attitude scores)
# --------------------------------------------------------------------------

def run_clustering(df, k=4, features=None):
    features = features or LIKERT_FEATURES
    X = df[features].fillna(df[features].median())
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(Xs)
    sil = silhouette_score(Xs, labels) if k > 1 else np.nan
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    return {
        "labels": labels, "silhouette": sil, "coords": coords,
        "explained_var": pca.explained_variance_ratio_, "model": km,
        "centers": km.cluster_centers_, "features": features,
    }


# --------------------------------------------------------------------------
# 5. CLASSIFICATION (predict likely_to_use)
# --------------------------------------------------------------------------

def get_classification_preprocessor():
    categorical_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(transformers=[
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ("num", numeric_pipe, NUMERIC_FEATURES),
    ])


def get_classifier(name, params):
    if name == "KNN":
        return KNeighborsClassifier(**params)
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=RANDOM_STATE, **params)
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    raise ValueError(f"Unknown model {name}")


def build_classification_pipeline(name, params):
    return Pipeline(steps=[("preprocess", get_classification_preprocessor()),
                            ("model", get_classifier(name, params))])


def split_classification_data(df, test_size=0.25):
    X = df[ALL_CLASSIFICATION_FEATURES]
    y = df["likely_to_use_binary"]
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)


def evaluate_classifier(pipe, X_train, X_test, y_train, y_test):
    pipe.fit(X_train, y_train)
    train_pred, test_pred = pipe.predict(X_train), pipe.predict(X_test)
    train_proba, test_proba = pipe.predict_proba(X_train)[:, 1], pipe.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, test_pred)
    tn, fp, fn, tp = cm.ravel()
    total_errors, total_preds = fp + fn, cm.sum()

    return {
        "train_accuracy": accuracy_score(y_train, train_pred), "test_accuracy": accuracy_score(y_test, test_pred),
        "train_precision": precision_score(y_train, train_pred, zero_division=0), "test_precision": precision_score(y_test, test_pred, zero_division=0),
        "train_recall": recall_score(y_train, train_pred, zero_division=0), "test_recall": recall_score(y_test, test_pred, zero_division=0),
        "train_f1": f1_score(y_train, train_pred, zero_division=0), "test_f1": f1_score(y_test, test_pred, zero_division=0),
        "train_roc_auc": roc_auc_score(y_train, train_proba), "test_roc_auc": roc_auc_score(y_test, test_proba),
        "confusion_matrix": cm, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fp_pct_of_total": round(fp / total_preds * 100, 2), "fn_pct_of_total": round(fn / total_preds * 100, 2),
        "fp_pct_of_errors": round(fp / total_errors * 100, 2) if total_errors else 0.0,
        "fn_pct_of_errors": round(fn / total_errors * 100, 2) if total_errors else 0.0,
        "roc_curve": roc_curve(y_test, test_proba), "fitted_pipeline": pipe, "test_proba": test_proba,
    }


# --------------------------------------------------------------------------
# 6. REGRESSION (predict willingness to pay / spend)
# --------------------------------------------------------------------------

REGRESSION_FEATURES = LIKERT_FEATURES + ["age", "monthly_income_inr"]


def get_regression_preprocessor():
    numeric_pipe = Pipeline(steps=[("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer(transformers=[("num", numeric_pipe, REGRESSION_FEATURES)])


def get_regressor(name, params):
    if name == "Linear (Ridge)":
        return Ridge(**params)
    if name == "KNN":
        return KNeighborsRegressor(**params)
    if name == "Decision Tree":
        return DecisionTreeRegressor(random_state=RANDOM_STATE, **params)
    if name == "Random Forest":
        return RandomForestRegressor(random_state=RANDOM_STATE, **params)
    raise ValueError(f"Unknown model {name}")


def build_regression_pipeline(name, params):
    return Pipeline(steps=[("preprocess", get_regression_preprocessor()), ("model", get_regressor(name, params))])


def split_regression_data(df, target_col, test_size=0.25):
    X = df[REGRESSION_FEATURES]
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)


def evaluate_regressor(pipe, X_train, X_test, y_train, y_test):
    pipe.fit(X_train, y_train)
    train_pred, test_pred = pipe.predict(X_train), pipe.predict(X_test)
    return {
        "train_r2": r2_score(y_train, train_pred), "test_r2": r2_score(y_test, test_pred),
        "train_mae": mean_absolute_error(y_train, train_pred), "test_mae": mean_absolute_error(y_test, test_pred),
        "train_rmse": np.sqrt(mean_squared_error(y_train, train_pred)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, test_pred)),
        "test_pred": test_pred, "y_test": y_test, "fitted_pipeline": pipe,
    }


# --------------------------------------------------------------------------
# 7. ASSOCIATION RULE MINING (dish / occasion / channel baskets)
# --------------------------------------------------------------------------

def run_apriori(df, min_support=0.08, min_lift=1.2, max_len=3):
    from mlxtend.frequent_patterns import apriori, association_rules
    cols = basket_columns(df)
    basket = df[cols].astype(bool)
    freq_items = apriori(basket, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq_items.empty:
        return pd.DataFrame(), freq_items
    rules = association_rules(freq_items, metric="lift", min_threshold=min_lift)
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
    return rules, freq_items
