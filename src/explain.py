"""Per-customer explanations: exact SHAP values from XGBoost, summed per original column."""
import pandas as pd
import xgboost as xgb

from .churn import CATEGORICAL, NUMERIC


def shap_by_feature(pipeline, data: pd.DataFrame) -> pd.DataFrame:
    """One row per customer, one column per original feature, in log-odds."""
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    contribs = model.get_booster().predict(xgb.DMatrix(prep.transform(data)), pred_contribs=True)[:, :-1]
    # Walk the transformed columns in order: numerics first, then each category's one-hot block
    owners = list(NUMERIC)
    encoder = prep.named_transformers_["cat"]
    for col, cats, dropped in zip(CATEGORICAL, encoder.categories_, encoder.drop_idx_):
        owners += [col] * (len(cats) - (dropped is not None))
    if len(owners) != contribs.shape[1]:
        raise RuntimeError("Transformed columns do not match the expected features.")
    return pd.DataFrame(contribs, columns=owners, index=data.index).T.groupby(level=0).sum().T
