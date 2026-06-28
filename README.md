# Freeze-Dry Meal Service - Customer Segmentation & Demand Dashboard

A Streamlit dashboard analyzing survey data for a freeze-dried home-cooked
meal service (Hyderabad), covering **descriptive, diagnostic, predictive,
and association** analytics across two customer segments
(NRI/Family-sending and Traveler/Student).

## What's inside

| File | Purpose |
|---|---|
| `app.py` | Streamlit app - 8 pages (Overview, Descriptive Analytics, Cross-Tabulation, Clustering, Classification, Regression, Association Rules, Findings) |
| `utils.py` | Data loading, diagnostic statistics (chi-square, Cramer's V, Mann-Whitney), clustering, and modelling helpers |
| `data/freeze_dry_survey_synthetic.csv` | Bundled sample dataset (520 synthetic respondents); replace via the sidebar uploader with real survey data once collected |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | App theme |

## Objectives covered

1. **Descriptive analysis** - segment mix, price/spend distributions, cross-tabulation
   of any attribute against purchase intent with a chi-square test (p-value + Cramer's V).
1b. **Descriptive Analytics (Correlations) page** - summary statistics (mean,
   median, std, skew) for every numeric variable, a full correlation heatmap,
   auto-generated plain-language insights on the strongest correlated pairs,
   and an interactive scatter explorer with an OLS trendline for any two
   variables, segmented by customer type.
2. **Diagnostic analysis** - standardized residuals flag which specific categories
   drive any association; Mann-Whitney U compares continuous variables (price, age)
   between likely and unlikely buyers.
3. **Clustering** - KMeans on the 8 attitude/priority Likert scores (Section D of the
   survey), with a PCA scatter and (for the bundled demo data only) a comparison
   against the synthetic ground-truth persona.
4. **Classification** - predicts `likely_to_use` via a shared sklearn pipeline across
   four selectable models: **KNN, Decision Tree, Random Forest, Gradient Boosting**.
   Confusion matrix, ROC curve, and FP/FN breakdown included.
5. **Regression** - predicts `max_price_per_kg_inr` or `monthly_spend_inr` via
   **Linear (Ridge), KNN, Decision Tree, Random Forest**. R-squared, MAE, RMSE,
   actual-vs-predicted scatter, residual distribution.
6. **Association rule mining** - Apriori on the multi-select dish/occasion/channel
   questions (C1-C3), with adjustable support/lift thresholds and a support-vs-confidence
   bubble chart.
7. **Findings** - an auto-generated narrative summary computed live from the current
   dataset.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`. Use the sidebar to upload your own collected
survey CSV (same column schema as the bundled sample), or leave it blank to
explore the bundled synthetic dataset.

## Deploy to Streamlit Community Cloud (via GitHub)

1. Push this folder's contents to a new GitHub repo (including `data/` if you
   want the sample bundled):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: freeze-dry dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub,
   click **New app**, select the repo, branch (`main`), and main file path (`app.py`).
3. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically.
4. Every `git push` redeploys the app automatically.

### If you hit `ModuleNotFoundError` on Streamlit Cloud
That means a package used in your code is missing from `requirements.txt`.
Add it, commit, push, then **Manage app -> Reboot app**.

## Expected column schema (bundled sample / your own collected data)

Demographics: `age, age_group, gender, locality, occupation, monthly_income_inr,
income_bracket, household_size_bracket`

Screening: `segment` (NRI_Family / Traveler_Student / Neither)

Behavior: `heard_of_freeze_dry, used_freeze_dry_before, frequency_sending_food,
method_*` (binary columns)

Preferences: `dish_*, occasion_*, channel_*` (binary columns), `packaging_pref`

Attitudes (Likert 1-5): `taste_importance, price_importance, shelf_life_importance,
hygiene_importance, convenience_importance, brand_trust_importance,
variety_importance, speed_importance`

Purchase intent: `likelihood_to_use, likely_to_use (Yes/No), max_price_per_kg_inr,
min_order_qty_kg, monthly_spend_inr, willing_pay_extra_speed, would_recommend`

## Notes on methodology

- **`true_persona`** in the bundled sample is a synthetic ground-truth label used
  only to validate that clustering recovers real segments in the demo data - it
  is not a real survey question and won't exist once you upload real responses.
- **Class balance**: the bundled sample is close to 50/50 on `likely_to_use`, so
  no class-weighting was needed for the demo models; if your real collected data
  is imbalanced, consider adding `class_weight="balanced"` to the tree-based
  classifiers in `utils.get_classifier()`.
- **FN vs FP**: for a demand-validation use case, a false negative (a genuinely
  interested customer predicted as "not likely") is arguably the costlier error,
  since it risks under-investing in a real segment - keep that framing in mind
  when comparing models.
