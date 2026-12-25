# Telco Customer Churn Prediction

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://telco-customer-churn-capstone-guouq7cvxpmwmxjy6fiepq.streamlit.app/)

**Live demo:** [open the churn prediction app](https://telco-customer-churn-capstone-guouq7cvxpmwmxjy6fiepq.streamlit.app/)

An end-to-end capstone project that finds telecom customers who are likely to leave, so a retention team can contact them first. It covers data cleaning, EDA, model selection, evaluation and a Streamlit app.

By Md. Sajedul Islam. See the [slides](reports/Telco_Churn_Presentation.pdf) for a short version.

## Result

The selected model is a tuned **XGBoost** classifier, tested once on 1,409 customers it had never seen.

| Metric | Test score | 95% interval |
|---|---|---|
| ROC-AUC | 0.848 | 0.826 to 0.868 |
| PR-AUC | 0.666 | 0.613 to 0.715 |
| Recall | 0.767 | 0.724 to 0.809 |
| Precision | 0.530 | 0.489 to 0.573 |
| F1 | 0.627 | 0.589 to 0.664 |

It caught 287 of 374 churners. Contacting the riskiest 30% of customers would reach 67% of all churners.

![Test evaluation](reports/figures/07_test_evaluation.png)

## Main findings

- 26.5% of customers churned, and they account for 30.5% of monthly charges.
- 55.5% of all churn happens in the first 12 months.
- Customers on month-to-month contracts with fiber internet are 30% of the base but 62% of churn.
- Contract, tenure and internet service matter most. Gender shows no significant relationship with churn.

The charts behind these are in [Exploratory data analysis](#exploratory-data-analysis).

## Contents

[Data](#data) | [Exploratory data analysis](#exploratory-data-analysis) | [How the model was chosen](#how-the-model-was-chosen) | [The app](#the-app) | [Run it](#run-it) | [Deploy](#deploy-on-streamlit-community-cloud) | [Limitations](#limitations)

## Data

The [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset: 7,043 customers and 21 columns.

| Check | What was found | What was done |
|---|---|---|
| Missing values | 11 blank `TotalCharges` hidden as text, all with `tenure = 0` | Set to 0, because these customers have not been billed yet |
| Data types | `TotalCharges` stored as text | Converted to a number |
| Duplicates | No repeated rows or IDs. 22 rows match another row apart from the ID | Kept, because they are different customers |
| Outliers | None by the 1.5 x IQR rule | Nothing changed |
| Consistency | `TotalCharges` tracks `tenure x MonthlyCharges` (correlation 0.9996) | Nothing changed |
| Redundant categories | `No internet service` and `No phone service` repeat other columns | Merged into `No` |

## Exploratory data analysis

The full analysis, with code for every step, is in the [notebook](notebooks/telco_churn_capstone.ipynb).

### 1. How big is the problem?

| | Customers | Monthly charges |
|---|---|---|
| Churned | 1,869 (26.5%) | $139,131 (30.5%) |
| Total | 7,043 | $456,117 |

About one customer in four left, and those customers paid more than average. Because the classes are uneven, a model that predicts "nobody leaves" would be 73% accurate and useless. That is why accuracy is not the main metric here.

### 2. Who leaves: new customers with higher bills

![Tenure, monthly charges and total charges for churned and retained customers](reports/figures/02_numeric_distributions.png)

| Median | Stayed | Churned |
|---|---|---|
| Tenure | 38 months | 10 months |
| Monthly charges | $64.43 | $79.65 |
| Total charges | $1,679.53 | $703.55 |

Churned customers pile up at very short tenure and at monthly charges of about $70 to $105. Their total charges are low only because they did not stay long.

### 3. When they leave: mostly in the first year

![Churn rate by tenure](reports/figures/04_churn_by_tenure.png)

The churn rate is 53% in the first 6 months and 7% after five years. The first 12 months hold 55.5% of all churn, so early support matters most.

### 4. Which groups leave most

![Churn rate by category](reports/figures/03_churn_by_category.png)

- **Contract:** 43% of month-to-month customers left, against 3% on two-year contracts.
- **Payment:** electronic check users churn at 45%, about three times the rate of automatic credit card payers (15%).
- **Internet:** fiber customers churn at 42%, DSL customers at 19%.
- **Security and support:** among internet customers, churn is about 15% with online security or tech support, and about 42% without. The chart shows 31% for "No" because it also counts customers with no internet.
- **Gender:** almost no difference (27% and 26%).

### 5. The highest-risk segment

![Churn by contract and internet service](reports/figures/05_contract_internet.png)

Month-to-month customers with fiber have a 55% churn rate. They are 30% of customers and 62% of all churn, so a retention budget should start here.

### 6. Are these differences real?

Each of the 19 features was tested against churn: chi-square for categories and Mann-Whitney U for numbers, with a Holm correction for running many tests. 17 of the 19 are significant. The strongest are:

| Feature | Effect size | Measure |
|---|---|---|
| Tenure | 0.480 | Rank-biserial |
| Contract | 0.410 | Cramér's V |
| Internet service | 0.322 | Cramér's V |
| Payment method | 0.303 | Cramér's V |
| Total charges | 0.301 | Rank-biserial |

Only gender and phone service show no significant link. The two measures are on different scales, so compare sizes within the same measure.

### What the EDA changed in the modelling

- Uneven classes: models are compared on PR-AUC, not accuracy.
- `TotalCharges` is nearly `tenure x MonthlyCharges` (VIF 9.5), so single coefficients of a linear model should not be read on their own.
- No outliers were found, so no values were capped or removed.

## How the model was chosen

1. The test set (20%) was held out before any modelling.
2. Nine models, including a dummy baseline, were compared with repeated 5-fold cross-validation.
3. The best four were tuned and compared again on 20 new folds.

| Tuned model | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| **XGBoost** | **0.670** | **0.849** | **0.134** |
| Gradient Boosting | 0.668 | 0.849 | 0.134 |
| Random Forest | 0.664 | 0.848 | 0.135 |
| Logistic Regression | 0.661 | 0.846 | 0.135 |

XGBoost had the best average, but the margin is small: it beat Gradient Boosting in only 11 of 20 folds. Five engineered features, SMOTE and class weights were also tested. None improved ranking quality, so none are used. The 0.30 decision threshold gave the best F1 on out-of-fold training predictions.

### What the model relies on

![Feature importance](reports/figures/08_feature_importance.png)

The model leans on the same features the EDA pointed to: tenure, contract and internet service.

## The app

Try it [live on Streamlit](https://telco-customer-churn-capstone-guouq7cvxpmwmxjy6fiepq.streamlit.app/).

![Prediction page](reports/figures/09_app_predict.png)

Four pages: an overview dashboard, a single-customer prediction with its reasons, CSV scoring with a downloadable result, and model performance.

## Project structure

```
app.py                  Streamlit app
src/churn.py            Cleaning and feature code shared by the notebook and the app
src/explain.py          Per-customer SHAP explanations
notebooks/              Full analysis, code explained in Bangla
reports/                Notebook as HTML, the presentation as PDF, and all charts
models/                 Trained pipeline, metrics and threshold
data/raw, data/processed
tests/                  Automated tests
```

## Run it

Use Python 3.13.

```bash
git clone https://github.com/iammdsajedulislam/telco-customer-churn-capstone.git
cd telco-customer-churn-capstone
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To re-run the notebook (about 5 minutes) and the tests:

```bash
pip install -r requirements-dev.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/telco_churn_capstone.ipynb
pytest
```

On a Mac, XGBoost also needs `brew install libomp`.

## Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose to create an app.
2. Pick this repository, branch `main`, and main file `app.py`.
3. In the advanced settings, select **Python 3.13**. The saved model needs the package versions in `requirements.txt`.
4. Deploy.

## Limitations

- The data is a single snapshot. The model says who is at risk, not when they will leave.
- The findings are associations, not proven causes. Test an offer with an A/B test before rolling it out.
- The model ranks senior citizens less accurately (ROC-AUC 0.79, against 0.85 for others). That test group has only 222 customers.
- The threshold is based on F1. With real costs for an offer and a lost customer, choose it from those instead.
