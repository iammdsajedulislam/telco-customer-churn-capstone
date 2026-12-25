"""Shared cleaning and feature code used by the notebook, the app and the tests."""
import pandas as pd

ID_COL = "customerID"
TARGET = "Churn"
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
               "MultipleLines", "InternetService", *INTERNET_ADDONS, "Contract",
               "PaperlessBilling", "PaymentMethod"]
RAW_FEATURES = NUMERIC + CATEGORICAL
ENGINEERED = ["NumAddons", "AvgChargePerMonth", "ChargeGap", "AutoPay", "FiberMonthToMonth"]

YES_NO = {"Yes", "No"}
ALLOWED = {
    "gender": {"Female", "Male"},
    **{c: YES_NO for c in ["SeniorCitizen", "Partner", "Dependents", "PhoneService",
                           "MultipleLines", "PaperlessBilling", *INTERNET_ADDONS]},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaymentMethod": {"Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"},
}


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply every cleaning step from the notebook. Raises ValueError on bad input."""
    missing = [c for c in RAW_FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df = raw.copy()

    # 1. Trim stray spaces from every text column
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip()

    # 2. Numeric columns: blank text becomes NaN
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. A customer in month 0 has not been billed yet, so TotalCharges is 0
    df.loc[df["TotalCharges"].isna() & df["tenure"].eq(0), "TotalCharges"] = 0.0

    # 4. SeniorCitizen 0/1 -> No/Yes, like the other flags
    df["SeniorCitizen"] = df["SeniorCitizen"].astype("string").replace(
        {"0": "No", "1": "Yes", "0.0": "No", "1.0": "Yes"})

    # 5. "No internet service" / "No phone service" repeat other columns -> "No"
    df[INTERNET_ADDONS] = df[INTERNET_ADDONS].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

    # 6. Duplicates: only judged by customerID, since two customers can share every other value
    if ID_COL in df:
        df = df.drop_duplicates()
        if df[ID_COL].duplicated().any():
            raise ValueError("The same customerID appears with different values.")

    # 7. Validate
    bad = [c for c in NUMERIC if df[c].isna().any() or (df[c] < 0).any()]
    bad += [c for c, ok in ALLOWED.items() if not df[c].isin(ok).all()]
    if bad:
        raise ValueError(f"Missing or unexpected values in: {', '.join(bad)}")

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(object)
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features only, so nothing leaks between train and test."""
    out = df.copy()
    out["NumAddons"] = (out[INTERNET_ADDONS] == "Yes").sum(axis=1)
    out["AvgChargePerMonth"] = (out["TotalCharges"] / out["tenure"].where(out["tenure"] > 0)
                                ).fillna(out["MonthlyCharges"])
    # Positive: the customer pays more now than their historical average
    out["ChargeGap"] = out["MonthlyCharges"] - out["AvgChargePerMonth"]
    out["AutoPay"] = out["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})
    out["FiberMonthToMonth"] = ((out["InternetService"] == "Fiber optic")
                                & (out["Contract"] == "Month-to-month")
                                ).map({True: "Yes", False: "No"})
    return out
