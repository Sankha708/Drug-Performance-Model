from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


DATA_FILE = Path(__file__).with_name("Drugs_Performance.csv")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    required_columns = {"Age", "Drugs_Perf"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df.sort_values("Age").reset_index(drop=True)


@st.cache_resource
def train_model(df: pd.DataFrame) -> Pipeline:
    model = Pipeline(
        [
            ("polynomial_features", PolynomialFeatures(degree=2, include_bias=False)),
            ("linear_regression", LinearRegression()),
        ]
    )
    model.fit(df[["Age"]], df["Drugs_Perf"])
    return model


def model_metrics(model: Pipeline, df: pd.DataFrame) -> dict[str, float]:
    predictions = model.predict(df[["Age"]])
    return {
        "r2": r2_score(df["Drugs_Perf"], predictions),
        "mae": mean_absolute_error(df["Drugs_Perf"], predictions),
        "rmse": float(np.sqrt(mean_squared_error(df["Drugs_Perf"], predictions))),
    }


def model_formula(model: Pipeline) -> str:
    regressor = model.named_steps["linear_regression"]
    age_coef, age_squared_coef = regressor.coef_
    return (
        f"{regressor.intercept_:.6f} + "
        f"{age_coef:.6f} x Age + "
        f"{age_squared_coef:.6f} x Age^2"
    )


def main() -> None:
    st.set_page_config(page_title="Drug Performance Model", page_icon=".", layout="wide")
    st.title("Drug Performance Model")

    st.info(
        "Educational model only. This app uses a small two-column dataset and must "
        "not be used for medical, dosage, treatment, or patient-care decisions."
    )

    try:
        data = load_data()
        model = train_model(data)
    except Exception as exc:
        st.error(f"Could not load the project data: {exc}")
        st.stop()

    metrics = model_metrics(model, data)
    min_age = int(data["Age"].min())
    max_age = int(data["Age"].max())

    summary_col, predictor_col = st.columns([1.2, 1])

    with summary_col:
        st.subheader("Dataset")
        st.metric("Rows", f"{len(data)}")
        st.metric("Age range", f"{min_age} to {max_age}")
        st.metric("Missing values", f"{int(data.isna().sum().sum())}")

        st.subheader("Model Check")
        st.write(f"Formula learned by the model: `{model_formula(model)}`")
        st.write(
            "The near-perfect score means the target is almost exactly a quadratic "
            "function of age in this dataset."
        )

        metric_cols = st.columns(3)
        metric_cols[0].metric("R2", f"{metrics['r2']:.4f}")
        metric_cols[1].metric("MAE", f"{metrics['mae']:.6f}")
        metric_cols[2].metric("RMSE", f"{metrics['rmse']:.6f}")

    with predictor_col:
        st.subheader("Prediction")
        age = st.slider("Age", min_value=min_age, max_value=max_age, value=42)
        prediction = model.predict(pd.DataFrame({"Age": [age]}))[0]
        st.metric("Predicted performance score", f"{prediction:.2f}")

        st.caption(
            "Predictions are limited to the observed age range because the data "
            "does not support real-world extrapolation."
        )

    st.subheader("Data Preview")
    st.dataframe(data, width="stretch")

    st.subheader("Age vs Performance")
    chart_data = data.rename(columns={"Drugs_Perf": "Drug performance"})
    st.line_chart(chart_data, x="Age", y="Drug performance")


if __name__ == "__main__":
    main()
