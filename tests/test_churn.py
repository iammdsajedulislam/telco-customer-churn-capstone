import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.churn import RAW_FEATURES, clean_data
from src.explain import shap_by_feature


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


@pytest.fixture(scope="module")
def model():
    return joblib.load(ROOT / "models/churn_model.joblib")


def test_cleaning(raw):
    df = clean_data(raw)
    assert len(df) == 7043 and df.isna().sum().sum() == 0
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert set(df["SeniorCitizen"]) == {"No", "Yes"}


def test_exact_duplicates_are_removed(raw):
    assert len(clean_data(pd.concat([raw, raw.head(3)]))) == len(raw)


def test_lookalike_customers_without_id_are_kept(raw):
    no_id = raw.drop(columns="customerID")
    assert len(clean_data(no_id)) == len(no_id)


@pytest.mark.parametrize("column,value", [("Contract", "Weekly"), ("MonthlyCharges", -5), ("TotalCharges", " ")])
def test_bad_values_are_rejected(raw, column, value):
    bad = raw[raw["tenure"] > 0].head(5).copy()
    bad[column] = value
    with pytest.raises(ValueError, match=column):
        clean_data(bad)


def test_missing_column_is_rejected(raw):
    with pytest.raises(ValueError, match="tenure"):
        clean_data(raw.drop(columns="tenure"))


def test_saved_model_reproduces_reported_auc(raw, model):
    df = clean_data(raw)
    y = (df["Churn"] == "Yes").astype(int)
    _, X_test, _, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
    meta = json.loads((ROOT / "models/metadata.json").read_text())
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) == pytest.approx(meta["test"]["ROC-AUC"][0], abs=1e-6)


def test_shap_values_add_up_to_the_prediction(raw, model):
    df = clean_data(raw).head(200)
    s = shap_by_feature(model, df)
    assert set(s.columns) == set(RAW_FEATURES)
    p = model.predict_proba(df)[:, 1]
    bias = np.log(p / (1 - p)) - s.sum(axis=1).to_numpy()
    assert np.ptp(bias) < 1e-3  # the remainder is one constant for everybody


def test_app_starts():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "7,043"
