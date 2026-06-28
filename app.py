"""
app.py
Freeze-Dried Home-Cooked Meal Service - Customer Segmentation & Demand
Analysis Dashboard.

Pages: Overview | Cross-Tabulation | Customer Segments (Clustering) |
       Purchase Prediction (Classification) | Willingness to Pay (Regression) |
       Association Rules | Findings
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

import utils

st.set_page_config(page_title="Freeze-Dry Meal Service Dashboard", layout="wide")

# --------------------------------------------------------------------------
# DATA LOADING (sidebar upload, fallback to bundled sample)
# --------------------------------------------------------------------------
st.sidebar.title("Freeze-Dry Meal Service")
uploaded = st.sidebar.file_uploader("Upload survey CSV (optional)", type=["csv"])

@st.cache_data
def get_data(file):
    raw = utils.load_raw(file)
    return utils.prepare(raw)

if uploaded is not None:
    df = get_data(uploaded)
    st.sidebar.success(f"Loaded {len(df)} rows from uploaded file")
else:
    df = get_data("data/freeze_dry_survey_synthetic.csv")
    st.sidebar.info(f"Using bundled sample data ({len(df)} respondents)")

PAGE = st.sidebar.radio("Navigate", [
    "Overview", "Descriptive Analytics (Correlations)", "Cross-Tabulation",
    "Customer Segments (Clustering)", "Purchase Prediction (Classification)",
    "Willingness to Pay (Regression)", "Association Rules", "Findings",
])

st.sidebar.markdown("---")
st.sidebar.caption("NRI/Family & Traveler/Student segments, Hyderabad freeze-dry meal service")

# ==========================================================================
# PAGE 1: OVERVIEW
# ==========================================================================
if PAGE == "Overview":
    st.title("Overview")
    st.caption("Survey-based market validation for a freeze-dried home-cooked meal service")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Respondents", len(df))
    c2.metric("Likely to use", f"{df['likely_to_use_binary'].mean()*100:.1f}%")
    c3.metric("Median max price/kg", f"Rs {df['max_price_per_kg_inr'].median():.0f}")
    c4.metric("Median monthly spend", f"Rs {df['monthly_spend_inr'].median():.0f}")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(df, names="segment", title="Respondent segment mix", hole=0.4,
                      color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, width='stretch')
    with col2:
        fig = px.histogram(df, x="max_price_per_kg_inr", color="segment", nbins=30,
                            title="Max price willing to pay (Rs/kg)", marginal="box",
                            color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, width='stretch')

    st.subheader("Sample of the data")
    st.dataframe(df.head(20), width='stretch')

# ==========================================================================
# PAGE 1B: DESCRIPTIVE ANALYTICS (CORRELATIONS)
# ==========================================================================
elif PAGE == "Descriptive Analytics (Correlations)":
    st.title("Descriptive Analytics: Correlation-Based Insights")
    st.caption("Summary statistics and correlation analysis across all numeric survey variables")

    st.subheader("Summary statistics")
    desc = utils.descriptive_stats(df)
    st.dataframe(desc, width="stretch")
    st.caption("'skew' > 1 or < -1 indicates a noticeably right- or left-skewed variable "
               "(e.g. income and price tend to be right-skewed - a few high values pull the mean above the median).")

    st.subheader("Correlation heatmap")
    corr = utils.correlation_matrix(df)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
                     title="Correlation matrix - all numeric variables", aspect="auto")
    fig.update_layout(height=600)
    st.plotly_chart(fig, width='stretch')

    st.subheader("Auto-generated insights (top correlated pairs)")
    pairs = utils.top_correlations(corr, top_n=8)
    for sentence in utils.correlation_insight_sentences(pairs):
        st.markdown(f"- {sentence}")
    st.caption("Generated automatically from the current dataset - re-run after uploading real "
               "survey responses to get fresh insights.")

    st.subheader("Explore a relationship")
    col1, col2 = st.columns(2)
    numeric_cols = utils.DESCRIPTIVE_NUMERIC_COLS
    with col1:
        x_var = st.selectbox("X variable", numeric_cols, index=numeric_cols.index("monthly_income_inr"))
    with col2:
        y_var = st.selectbox("Y variable", numeric_cols, index=numeric_cols.index("max_price_per_kg_inr"))

    fig = px.scatter(df, x=x_var, y=y_var, color="segment", trendline="ols",
                      title=f"{x_var} vs {y_var}, by segment",
                      color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, width='stretch')
    r_val = df[[x_var, y_var]].corr().iloc[0, 1]
    st.markdown(f"Correlation between **{x_var}** and **{y_var}**: r = **{r_val:.2f}** "
                f"({utils._strength_label(r_val)} {'positive' if r_val > 0 else 'negative'} relationship).")

# ==========================================================================
# PAGE 2: CROSS-TABULATION (descriptive + chi-square)
# ==========================================================================
elif PAGE == "Cross-Tabulation":
    st.title("Cross-Tabulation: attributes vs purchase intent")

    cat_options = ["segment", "gender", "occupation", "packaging_pref",
                    "frequency_sending_food", "age_group", "income_bracket"]
    chosen = st.selectbox("Choose an attribute", cat_options)

    result = utils.chi_square_test(df, chosen)
    ct_pct = result["crosstab"].div(result["crosstab"].sum(axis=1), axis=0) * 100

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = px.bar(ct_pct, barmode="stack", title=f"{chosen} vs likely_to_use (row %)",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(yaxis_title="% of respondents")
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.metric("Chi-square p-value", f"{result['p_value']:.4f}")
        st.metric("Cramer's V (effect size)", f"{result['cramers_v']:.3f}")
        sig = "Statistically significant (p < 0.05)" if result["p_value"] < 0.05 else "Not statistically significant"
        st.write(sig)

    st.subheader("Standardized residuals (which categories drive the association)")
    st.dataframe(result["std_residuals"], width='stretch')
    st.caption("Residuals beyond +/-2 indicate that category is significantly over/under-represented.")

    st.subheader("Likely-to-use rate by group")
    st.dataframe(utils.rate_table(df, chosen), width='stretch')

# ==========================================================================
# PAGE 3: CLUSTERING
# ==========================================================================
elif PAGE == "Customer Segments (Clustering)":
    st.title("Customer Segments (KMeans Clustering)")
    st.caption("Clustering on the 8 attitude/priority scores (Section D of the survey)")

    k = st.slider("Number of clusters (k)", 2, 6, 4)
    result = utils.run_clustering(df, k=k)

    col1, col2 = st.columns([2, 1])
    with col1:
        plot_df = pd.DataFrame(result["coords"], columns=["PC1", "PC2"])
        plot_df["Cluster"] = result["labels"].astype(str)
        plot_df["true_persona"] = df["true_persona"].values
        color_by = st.radio("Color by", ["Cluster (discovered)", "True persona (ground truth)"], horizontal=True)
        color_col = "Cluster" if color_by.startswith("Cluster") else "true_persona"
        fig = px.scatter(plot_df, x="PC1", y="PC2", color=color_col,
                          title="PCA projection of attitude scores",
                          color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.metric("Silhouette score", f"{result['silhouette']:.3f}")
        st.metric("Variance explained (2D)", f"{result['explained_var'].sum()*100:.1f}%")
        st.caption("'True persona' is a synthetic ground-truth label baked into the demo dataset to validate "
                   "whether clustering recovers real segments. Drop it when clustering your own collected data.")

    st.subheader("Cluster profile (average attitude scores)")
    profile = pd.DataFrame(result["centers"], columns=result["features"])
    profile.index.name = "Cluster"
    st.dataframe(profile.round(2), width='stretch')

    if df["true_persona"].nunique() > 1:
        st.subheader("Cluster vs true persona (validation)")
        st.dataframe(pd.crosstab(df["true_persona"], result["labels"]), width='stretch')

# ==========================================================================
# PAGE 4: CLASSIFICATION
# ==========================================================================
elif PAGE == "Purchase Prediction (Classification)":
    st.title("Predicting Likely-to-Use (Classification)")

    model_name = st.selectbox("Model", ["KNN", "Decision Tree", "Random Forest", "Gradient Boosting"])
    params = {}
    if model_name == "KNN":
        params["n_neighbors"] = st.slider("n_neighbors", 3, 25, 9)
    elif model_name == "Decision Tree":
        params["max_depth"] = st.slider("max_depth", 2, 15, 5)
    elif model_name == "Random Forest":
        params["n_estimators"] = st.slider("n_estimators", 50, 400, 200, step=50)
        params["max_depth"] = st.slider("max_depth", 2, 15, 6)
    elif model_name == "Gradient Boosting":
        params["n_estimators"] = st.slider("n_estimators", 50, 400, 150, step=50)
        params["max_depth"] = st.slider("max_depth", 2, 8, 3)

    Xtr, Xte, ytr, yte = utils.split_classification_data(df)
    pipe = utils.build_classification_pipeline(model_name, params)
    m = utils.evaluate_classifier(pipe, Xtr, Xte, ytr, yte)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{m['test_accuracy']*100:.1f}%")
    c2.metric("Test precision", f"{m['test_precision']*100:.1f}%")
    c3.metric("Test recall", f"{m['test_recall']*100:.1f}%")
    c4.metric("Test ROC-AUC", f"{m['test_roc_auc']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        cm = m["confusion_matrix"]
        fig = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual"),
                         x=["No", "Yes"], y=["No", "Yes"], color_continuous_scale="Blues",
                         title="Confusion matrix (test set)")
        st.plotly_chart(fig, width='stretch')
    with col2:
        fpr, tpr, _ = m["roc_curve"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{model_name} (AUC={m['test_roc_auc']:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"), name="Random baseline"))
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig, width='stretch')

    st.subheader("Error breakdown")
    err_df = pd.DataFrame({
        "Metric": ["False Positives", "False Negatives"],
        "% of all predictions": [m["fp_pct_of_total"], m["fn_pct_of_total"]],
        "% of total errors": [m["fp_pct_of_errors"], m["fn_pct_of_errors"]],
    })
    st.dataframe(err_df, width='stretch')

    st.subheader("Train vs test (overfitting check)")
    comp_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        "Train": [m["train_accuracy"], m["train_precision"], m["train_recall"], m["train_f1"], m["train_roc_auc"]],
        "Test": [m["test_accuracy"], m["test_precision"], m["test_recall"], m["test_f1"], m["test_roc_auc"]],
    })
    fig = px.bar(comp_df, x="Metric", y=["Train", "Test"], barmode="group",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, width='stretch')

# ==========================================================================
# PAGE 5: REGRESSION
# ==========================================================================
elif PAGE == "Willingness to Pay (Regression)":
    st.title("Willingness to Pay / Spend (Regression)")

    target_col = st.selectbox("Target variable", ["max_price_per_kg_inr", "monthly_spend_inr"])
    model_name = st.selectbox("Model", ["Linear (Ridge)", "KNN", "Decision Tree", "Random Forest"])
    params = {}
    if model_name == "Linear (Ridge)":
        params["alpha"] = st.slider("alpha (regularization)", 0.1, 10.0, 1.0)
    elif model_name == "KNN":
        params["n_neighbors"] = st.slider("n_neighbors", 3, 25, 9)
    elif model_name == "Decision Tree":
        params["max_depth"] = st.slider("max_depth", 2, 15, 5)
    elif model_name == "Random Forest":
        params["n_estimators"] = st.slider("n_estimators", 50, 400, 200, step=50)
        params["max_depth"] = st.slider("max_depth", 2, 15, 6)

    Xtr, Xte, ytr, yte = utils.split_regression_data(df, target_col)
    pipe = utils.build_regression_pipeline(model_name, params)
    m = utils.evaluate_regressor(pipe, Xtr, Xte, ytr, yte)

    c1, c2, c3 = st.columns(3)
    c1.metric("Test R-squared", f"{m['test_r2']:.3f}")
    c2.metric("Test MAE", f"Rs {m['test_mae']:.0f}")
    c3.metric("Test RMSE", f"Rs {m['test_rmse']:.0f}")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(x=m["y_test"], y=m["test_pred"], labels={"x": "Actual", "y": "Predicted"},
                          title="Actual vs Predicted")
        max_v = max(m["y_test"].max(), m["test_pred"].max())
        fig.add_shape(type="line", x0=0, y0=0, x1=max_v, y1=max_v, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig, width='stretch')
    with col2:
        residuals = m["y_test"].values - m["test_pred"]
        fig = px.histogram(residuals, nbins=25, title="Residual distribution",
                            labels={"value": "Residual (actual - predicted)"})
        st.plotly_chart(fig, width='stretch')

    st.subheader("Train vs test fit")
    comp_df = pd.DataFrame({"Metric": ["R2", "MAE", "RMSE"], "Train": [m["train_r2"], m["train_mae"], m["train_rmse"]],
                              "Test": [m["test_r2"], m["test_mae"], m["test_rmse"]]})
    st.dataframe(comp_df, width='stretch')

# ==========================================================================
# PAGE 6: ASSOCIATION RULES
# ==========================================================================
elif PAGE == "Association Rules":
    st.title("Association Rule Mining (Dishes / Occasions / Channels)")
    st.caption("Apriori algorithm on the multi-select survey questions (C1-C3)")

    min_support = st.slider("Minimum support", 0.02, 0.30, 0.08, step=0.01)
    min_lift = st.slider("Minimum lift", 1.0, 3.0, 1.2, step=0.1)

    rules, freq_items = utils.run_apriori(df, min_support=min_support, min_lift=min_lift)

    c1, c2 = st.columns(2)
    c1.metric("Frequent itemsets found", len(freq_items))
    c2.metric("Rules found (lift threshold)", len(rules))

    if len(rules) == 0:
        st.warning("No rules found at this support/lift threshold - try lowering the sliders.")
    else:
        display_rules = rules.copy()
        display_rules["antecedents"] = display_rules["antecedents"].apply(lambda x: ", ".join(x))
        display_rules["consequents"] = display_rules["consequents"].apply(lambda x: ", ".join(x))
        display_rules = display_rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(3)
        st.dataframe(display_rules.head(25), width='stretch')

        fig = px.scatter(display_rules.head(25), x="support", y="confidence", size="lift",
                          color="lift", hover_data=["antecedents", "consequents"],
                          title="Rules: support vs confidence (bubble size/color = lift)",
                          color_continuous_scale="Tealgrn")
        st.plotly_chart(fig, width='stretch')

# ==========================================================================
# PAGE 7: FINDINGS
# ==========================================================================
elif PAGE == "Findings":
    st.title("Findings & Recommendations")

    seg_rates = utils.rate_table(df, "segment")
    top_seg = seg_rates.iloc[0]
    price_diff = utils.continuous_group_diff(df, "max_price_per_kg_inr")

    st.markdown(f"""
**Segment with highest purchase intent:** `{top_seg['segment']}` at **{top_seg['rate_%']}%** likely-to-use,
{top_seg['deviation_pts']:+.1f} points vs the overall average of {top_seg['overall_rate_%']}%.

**Price willingness gap:** respondents who said "likely to use" have a median max-price of
Rs {price_diff['yes_median']:.0f}/kg vs Rs {price_diff['no_median']:.0f}/kg for those unlikely
(Mann-Whitney p = {price_diff['p_value']:.4f}).

**Segment mix:** {(df['segment']=='NRI_Family').mean()*100:.0f}% NRI/Family, {(df['segment']=='Traveler_Student').mean()*100:.0f}% Traveler/Student,
{(df['segment']=='Neither').mean()*100:.0f}% no clear use case (lower-priority for early go-to-market).

**Recommendation:** prioritize the segment(s) above for initial marketing spend and channel selection -
see the Cross-Tabulation and Association Rules pages for which channels and dish types resonate with each.
""")

    st.subheader("Quick reference: page-by-page summary")
    st.markdown("""
- **Cross-Tabulation** - which demographic/behavioral attributes are statistically associated with purchase intent
- **Customer Segments** - unsupervised clusters recovered from priority/attitude scores
- **Purchase Prediction** - how well demographics + attitudes predict likely buyers
- **Willingness to Pay** - what drives max price/kg and monthly spend
- **Association Rules** - which dishes, occasions, and channels tend to co-occur
""")
