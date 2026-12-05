from pathlib import Path
import json
import sys
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from src.api.client import (
    api_health,
    get_machines,
    get_readings,
    get_alerts,
    get_risk_history
)

# Allow imports from src/ whether Streamlit is launched from the project root
# or directly from the src directory.
SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from explainer import explain_prediction, global_feature_importance


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS = ROOT / "results"
MODELS = ROOT / "models"

st.set_page_config(
    page_title="EdgeOps AI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)
try:
    api_status = api_health()
    st.sidebar.success("FastAPI: Connected")
except Exception:
    st.sidebar.error("FastAPI: Disconnected")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.25);
            padding: 16px;
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Data loading and caching
# --------------------------------------------------

@st.cache_data
def load_results():
    comparison_path = RESULTS / "model_comparison.csv"
    summary_path = RESULTS / "dataset_summary.json"
    predictions_path = RESULTS / "example_predictions.csv"

    if not comparison_path.exists():
        raise FileNotFoundError(
            "model_comparison.csv not found. Run src/train.py first."
        )

    comparison = pd.read_csv(comparison_path)

    summary = {}
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as file:
            summary = json.load(file)

    predictions = pd.DataFrame()
    if predictions_path.exists():
        predictions = pd.read_csv(predictions_path)

    return comparison, summary, predictions


@st.cache_data(show_spinner="Calculating global SHAP importance...")
def load_global_shap(sample_size=200):
    """Calculate and cache global SHAP feature importance."""
    return global_feature_importance(sample_size=sample_size)


def existing_image(filename):
    path = RESULTS / filename
    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.info(f"Chart not found: {filename}")


# --------------------------------------------------
# Load and validate project results
# --------------------------------------------------

st.sidebar.title("⚙️ EdgeOps AI")
st.sidebar.caption("IoT Predictive Maintenance")
st.sidebar.divider()

try:
    comparison, summary, predictions = load_results()
except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
    st.error(f"Unable to load project results: {error}")
    st.stop()

required_metrics = {
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "pr_auc",
    "threshold",
}

if not required_metrics.issubset(comparison.columns):
    st.error("The model comparison file is missing required metrics.")
    st.stop()

models = comparison["model"].tolist()

if not models:
    st.error("No trained model results were found.")
    st.stop()

if not MODELS.exists():
    st.warning("The models directory does not exist.")


# --------------------------------------------------
# Sidebar navigation
# --------------------------------------------------

st.sidebar.subheader("Dashboard navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Overview",
        "Model Comparison",
        "Failure Analysis",
        "Feature Importance",
        "Prediction Explorer",
        "SHAP Global Analysis",
        "SHAP Prediction Explainer",
        "Live Machine Monitoring",
        "Historical Risk Intelligence",
        "AI Maintenance Assistant",
    ],
)

st.sidebar.divider()
st.sidebar.caption(
    "Dataset: UCI AI4I 2020\n\n"
    "Evaluation: held-out test set\n\n"
    "Thresholds: selected on validation data"
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("⚙️ EdgeOps AI")
st.markdown("### Industrial Machine Predictive Maintenance")
st.caption(
    "Machine-learning insights from industrial sensor data, "
    "with explainable failure predictions."
)
st.divider()


# ==================================================
# PAGE 1 — OVERVIEW
# ==================================================

if page == "Overview":
    st.subheader("System overview")

    total_rows = summary.get("dataset_rows", 10000)
    failures = summary.get("failure_count", 339)
    normal = summary.get("normal_count", 9661)
    failure_pct = summary.get(
        "failure_percentage",
        failures / total_rows * 100 if total_rows else 0,
    )

    best_row = comparison.loc[comparison["pr_auc"].idxmax()]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset observations", f"{total_rows:,}")
    col2.metric("Recorded failures", f"{failures:,}")
    col3.metric("Failure rate", f"{failure_pct:.2f}%")
    col4.metric("Best PR-AUC model", str(best_row["model"]))

    st.info(
        "Machine failure is a rare event in this dataset. Evaluate recall, "
        "precision, F1-score and PR-AUC alongside accuracy."
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Machine status distribution")
        status_df = pd.DataFrame(
            {
                "Machine status": ["Normal", "Failure"],
                "Observations": [normal, failures],
            }
        )

        fig = px.bar(
            status_df,
            x="Machine status",
            y="Observations",
            color="Machine status",
            text="Observations",
            title="Normal vs Failure",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Model performance snapshot")
        metric = st.selectbox(
            "Select performance metric",
            ["pr_auc", "recall", "f1_score", "precision", "accuracy"],
            format_func=lambda value: {
                "pr_auc": "PR-AUC",
                "recall": "Failure Recall",
                "f1_score": "Failure F1-score",
                "precision": "Failure Precision",
                "accuracy": "Accuracy",
            }[value],
            key="overview_metric",
        )

        fig = px.bar(
            comparison,
            x="model",
            y=metric,
            color="model",
            text=metric,
            title=f"Model comparison: {metric}",
        )
        fig.update_yaxes(range=[0, 1])
        fig.update_traces(texttemplate="%{text:.3f}")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Saved model artifacts")
    artifact_rows = []

    for model_name in models:
        filename = model_name.lower().replace(" ", "_") + ".joblib"
        artifact_path = MODELS / filename
        artifact_rows.append(
            {
                "Model": model_name,
                "Artifact": filename,
                "Available": artifact_path.exists(),
            }
        )

    st.dataframe(
        pd.DataFrame(artifact_rows),
        hide_index=True,
        use_container_width=True,
    )


# ==================================================
# PAGE 2 — MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":
    st.subheader("Compare trained models")

    display_names = {
        "accuracy": "Accuracy",
        "precision": "Failure Precision",
        "recall": "Failure Recall",
        "f1_score": "Failure F1-score",
        "pr_auc": "PR-AUC",
    }

    selected_metrics = st.multiselect(
        "Metrics to compare",
        list(display_names.keys()),
        default=["recall", "f1_score", "pr_auc"],
        format_func=lambda value: display_names[value],
    )

    if selected_metrics:
        chart_df = comparison.melt(
            id_vars="model",
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score",
        )
        chart_df["Metric"] = chart_df["Metric"].map(display_names)

        fig = px.bar(
            chart_df,
            x="model",
            y="Score",
            color="Metric",
            barmode="group",
            text="Score",
            title="Test-set performance by model",
        )
        fig.update_yaxes(range=[0, 1])
        fig.update_traces(texttemplate="%{text:.3f}")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Evaluation metrics")
    st.dataframe(
        comparison.style.format(
            {
                "threshold": "{:.4f}",
                "accuracy": "{:.4f}",
                "precision": "{:.4f}",
                "recall": "{:.4f}",
                "f1_score": "{:.4f}",
                "pr_auc": "{:.4f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download metrics CSV",
        data=comparison.to_csv(index=False).encode("utf-8"),
        file_name="edgeops_model_comparison.csv",
        mime="text/csv",
    )

    st.caption(
        "PR-AUC here is average precision. "
        "Metrics use the thresholds selected on validation data."
    )


# ==================================================
# PAGE 3 — FAILURE ANALYSIS
# ==================================================

elif page == "Failure Analysis":
    st.subheader("Confusion matrices")

    selected_model = st.selectbox(
        "Select model",
        models,
        key="confusion_model",
    )

    filename = (
        selected_model.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )
    existing_image(filename)

    st.caption(
        "Rows represent actual classes; columns represent predicted "
        "classes. The failure class is 1."
    )

    st.subheader("Failure detection trade-offs")
    fig = px.scatter(
        comparison,
        x="precision",
        y="recall",
        size="f1_score",
        color="model",
        hover_data=["f1_score", "pr_auc", "threshold"],
        range_x=[0, 1],
        range_y=[0, 1],
        title="Failure precision vs recall",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Higher recall means fewer missed failures; higher precision "
        "means fewer false alarms among predicted failures."
    )


# ==================================================
# PAGE 4 — FEATURE IMPORTANCE
# ==================================================

elif page == "Feature Importance":
    st.subheader("What influences model predictions?")

    feature_models = ["Random Forest", "XGBoost"]
    selected_model = st.selectbox(
        "Select feature-importance model",
        feature_models,
    )

    filename = selected_model.lower().replace(" ", "_")
    importance_path = RESULTS / f"{filename}_feature_importance.csv"

    if importance_path.exists():
        importance_df = pd.read_csv(importance_path)

        if importance_df.empty or "importance" not in importance_df.columns:
            st.warning("The feature-importance file contains no usable data.")
        else:
            max_features = max(3, min(20, len(importance_df)))
            default_features = min(10, len(importance_df))

            top_n = st.slider(
                "Number of features to display",
                min_value=3,
                max_value=max_features,
                value=default_features,
                key="traditional_importance_top_n",
            )

            top_df = (
                importance_df.nlargest(top_n, "importance")
                .sort_values("importance")
            )

            fig = px.bar(
                top_df,
                x="importance",
                y="feature",
                orientation="h",
                title=f"{selected_model}: feature importance",
                labels={
                    "importance": "Importance score",
                    "feature": "Feature",
                },
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                importance_df,
                hide_index=True,
                use_container_width=True,
            )

            st.download_button(
                "Download feature importance CSV",
                data=importance_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{filename}_feature_importance.csv",
                mime="text/csv",
            )
    else:
        st.warning(
            f"Feature-importance data not found: {importance_path.name}"
        )


# ==================================================
# PAGE 5 — PREDICTION EXPLORER
# ==================================================

elif page == "Prediction Explorer":
    st.subheader("Explore example predictions")

    if predictions.empty:
        st.warning(
            "Example predictions were not found. Run src/train.py first."
        )
    else:
        probability_columns = [
            column
            for column in predictions.columns
            if column.endswith("_failure_probability")
        ]

        if not probability_columns:
            st.warning(
                "No failure-probability columns were found in the "
                "saved predictions file."
            )
        else:
            selected_probability = st.selectbox(
                "Probability column",
                probability_columns,
            )

            threshold_column = (
                selected_probability.removesuffix(
                    "_failure_probability"
                )
                + "_prediction"
            )

            min_probability = st.slider(
                "Minimum failure probability",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                key="saved_prediction_min_probability",
            )

            filtered = predictions[
                predictions[selected_probability] >= min_probability
            ].copy()

            st.metric("Matching examples", len(filtered))

            fig = px.histogram(
                predictions,
                x=selected_probability,
                nbins=15,
                title="Distribution of example failure probabilities",
            )
            fig.update_layout(
                xaxis_title="Predicted failure probability",
                yaxis_title="Number of examples",
            )
            st.plotly_chart(fig, use_container_width=True)

            if threshold_column in filtered.columns:
                filtered["Predicted status"] = filtered[
                    threshold_column
                ].map({0: "Normal", 1: "Failure"})

            st.dataframe(
                filtered,
                hide_index=True,
                use_container_width=True,
            )

            st.download_button(
                "Download filtered predictions",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="edgeops_filtered_predictions.csv",
                mime="text/csv",
            )

            st.caption(
                "These are saved predictions from held-out test observations, "
                "not live sensor readings."
            )


# ==================================================
# PAGE 6 — SHAP GLOBAL ANALYSIS
# ==================================================

elif page == "SHAP Global Analysis":
    st.subheader("Global SHAP Feature Importance")
    st.markdown(
        """
        Understand which machine sensor features have the greatest
        average influence on the XGBoost model's predicted failure probability.
        """
    )

    sample_size = st.selectbox(
        "Number of observations used for global analysis",
        [100, 200, 500],
        index=1,
        help=(
            "A larger sample can provide a more representative global "
            "summary but takes longer to calculate."
        ),
        key="global_shap_sample_size",
    )

    try:
        with st.spinner("Calculating SHAP values..."):
            shap_results = load_global_shap(sample_size=sample_size)

        shap_df = pd.DataFrame(shap_results)

        if shap_df.empty:
            st.warning("No SHAP importance values were returned.")
        else:
            shap_df["display_feature"] = (
                shap_df["feature"]
                .str.replace("numeric__", "", regex=False)
                .str.replace("categorical__", "", regex=False)
            )

            top_n = st.slider(
                "Number of features to display",
                min_value=3,
                max_value=len(shap_df),
                value=len(shap_df),
                key="global_shap_top_n",
            )

            display_df = (
                shap_df.nlargest(top_n, "mean_absolute_shap")
                .sort_values("mean_absolute_shap")
            )

            fig = px.bar(
                display_df,
                x="mean_absolute_shap",
                y="display_feature",
                orientation="h",
                title="Global SHAP Feature Importance",
                labels={
                    "mean_absolute_shap": "Mean absolute SHAP value",
                    "display_feature": "Sensor feature",
                },
                text="mean_absolute_shap",
            )
            fig.update_traces(
                texttemplate="%{text:.5f}",
                textposition="outside",
            )
            fig.update_layout(
                yaxis_title="",
                xaxis_title="Mean absolute SHAP value",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Feature importance details")
            st.dataframe(
                shap_df[
                    ["display_feature", "mean_absolute_shap"]
                ].rename(
                    columns={
                        "display_feature": "Feature",
                        "mean_absolute_shap": "Mean absolute SHAP",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

            st.download_button(
                "Download global SHAP values",
                data=shap_df[
                    ["feature", "mean_absolute_shap"]
                ].to_csv(index=False).encode("utf-8"),
                file_name="edgeops_global_shap_importance.csv",
                mime="text/csv",
            )

            st.caption(
                "Higher mean absolute SHAP values indicate greater average "
                "influence on predicted failure probability. They do not "
                "indicate whether a feature increases or decreases risk."
            )

    except Exception as error:
        st.error(f"Unable to calculate SHAP importance: {error}")


# ==================================================
# PAGE 7 — SHAP PREDICTION EXPLAINER
# ==================================================

elif page == "SHAP Prediction Explainer":
    st.subheader("Individual Machine Failure Explanation")
    st.markdown(
        """
        Enter sensor readings to obtain an XGBoost failure prediction
        and understand how each transformed feature contributes to it.
        """
    )

    st.info(
        "Enter realistic sensor readings. This is an interactive prediction "
        "using the saved XGBoost model, not a live connection to an industrial machine."
    )

    with st.form("shap_prediction_form"):
        st.markdown("#### Machine information")

        machine_type = st.selectbox(
            "Machine type",
            ["L", "M", "H"],
            index=1,
            help="L = Low, M = Medium, H = High product quality variant.",
        )

        col1, col2 = st.columns(2)

        with col1:
            air_temperature = st.number_input(
                "Air temperature (K)",
                min_value=290.0,
                max_value=310.0,
                value=300.0,
                step=0.1,
            )
            rotational_speed = st.number_input(
                "Rotational speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500,
                step=10,
            )
            tool_wear = st.number_input(
                "Tool wear (min)",
                min_value=0,
                max_value=300,
                value=100,
                step=1,
            )

        with col2:
            process_temperature = st.number_input(
                "Process temperature (K)",
                min_value=300.0,
                max_value=320.0,
                value=310.0,
                step=0.1,
            )
            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=100.0,
                value=40.0,
                step=0.5,
            )

        submitted = st.form_submit_button(
            "Predict and explain",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            with st.spinner("Generating prediction and SHAP explanation..."):
                result = explain_prediction(
                    air_temperature=air_temperature,
                    process_temperature=process_temperature,
                    rotational_speed=rotational_speed,
                    torque=torque,
                    tool_wear=tool_wear,
                    machine_type=machine_type,
                )

            probability = result["failure_probability"]
            threshold = result["threshold"]
            status = result["predicted_status"]

            st.divider()
            st.subheader("Prediction result")

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric(
                "Failure probability",
                f"{probability * 100:.2f}%",
            )
            metric_col2.metric(
                "Classification threshold",
                f"{threshold * 100:.2f}%",
            )
            metric_col3.metric("Predicted status", status)

            if status == "Failure":
                st.error(
                    "The model classifies this machine as Failure. "
                    "Inspect the sensor readings and follow the appropriate "
                    "maintenance procedure."
                )
            else:
                st.success(
                    "The model classifies this machine as Normal. "
                    "Continue routine monitoring."
                )

            st.progress(
                min(max(float(probability), 0.0), 1.0),
                text="Predicted failure probability",
            )

            st.subheader("How did each feature influence the prediction?")

            contributions = pd.DataFrame(
                result["feature_contributions"]
            )

            contributions["display_feature"] = (
                contributions["feature"]
                .str.replace("numeric__", "", regex=False)
                .str.replace("categorical__", "", regex=False)
            )

            contributions = contributions.sort_values(
                "shap_value",
                ascending=True,
            )

            contributions["effect"] = contributions["shap_value"].apply(
                lambda value: (
                    "Increases failure risk"
                    if value > 0
                    else "Decreases failure risk"
                    if value < 0
                    else "No contribution"
                )
            )

            fig = px.bar(
                contributions,
                x="shap_value",
                y="display_feature",
                color="effect",
                orientation="h",
                color_discrete_map={
                    "Increases failure risk": "#D62728",
                    "Decreases failure risk": "#2CA02C",
                    "No contribution": "#7F7F7F",
                },
                title="SHAP contributions for this machine",
                labels={
                    "shap_value": "SHAP contribution to failure probability",
                    "display_feature": "Feature",
                    "effect": "Contribution direction",
                },
                hover_data={
                    "feature": True,
                    "shap_value": ":.6f",
                    "display_feature": False,
                },
            )
            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="gray",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                contributions[
                    ["display_feature", "shap_value", "effect"]
                ].rename(
                    columns={
                        "display_feature": "Feature",
                        "shap_value": "SHAP value",
                        "effect": "Effect",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

            st.subheader("Explanation validation")

            validation_col1, validation_col2, validation_col3 = st.columns(3)
            validation_col1.metric(
                "SHAP base value",
                f"{result['base_value']:.6f}",
            )
            validation_col2.metric(
                "Reconstructed probability",
                f"{result['reconstructed_probability']:.6f}",
            )
            validation_col3.metric(
                "Additivity difference",
                f"{result['additivity_difference']:.2e}",
            )

            st.caption(
                "SHAP values explain the model's prediction relative to its "
                "background dataset. Positive contributions push the failure "
                "probability upward; negative contributions push it downward. "
                "These are model explanations, not proof of physical causation."
            )

            st.download_button(
                "Download this prediction explanation",
                data=pd.DataFrame(
                    result["feature_contributions"]
                ).to_csv(index=False).encode("utf-8"),
                file_name="edgeops_shap_prediction_explanation.csv",
                mime="text/csv",
            )

        except Exception as error:
            st.error(f"Unable to generate prediction explanation: {error}")


# ==================================================
# PAGE 8 — LIVE MACHINE MONITORING
# ==================================================

elif page == "Live Machine Monitoring":

    import sqlite3


    st.subheader("Live Industrial Machine Monitoring")
    st.caption(
        "Real-time sensor readings, XGBoost predictions, "
        "operational risk alerts and SHAP explanations."
    )

    def load_live_data():
        """Load recent readings through the FastAPI backend."""
        response = get_readings(limit=1000)
        return pd.DataFrame(response.get("readings", []))


    @st.fragment(run_every="5s")
    def live_monitoring_view():

        try:
            live_df = load_live_data()

            if live_df.empty:
                st.info(
                    "Waiting for Kafka sensor events. "
                    "Start the IoT producer to receive readings."
                )
                return

            live_df["failure_probability"] = (
                pd.to_numeric(
                    live_df["failure_probability"],
                    errors="coerce"
                ) * 100
            )

            latest = (
                live_df.sort_values("id")
                .groupby("machine_id")
                .tail(1)
                .sort_values("machine_id")
            )

            total_readings = len(live_df)
            machine_count = live_df["machine_id"].nunique()

            elevated_count = latest["risk_level"].isin(
                ["ELEVATED", "HIGH"]
            ).sum()

            high_count = (latest["risk_level"] == "HIGH").sum()

            # ------------------------------------------
            # KPI metrics
            # ------------------------------------------

            st.markdown("### System overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Sensor Events", f"{total_readings:,}")
            col2.metric("Machines Online", machine_count)
            col3.metric("Machines at Risk", int(elevated_count))
            col4.metric("High-Risk Machines", int(high_count))

            st.caption(
                "Metrics use the latest stored reading for each machine. "
                "Machines are not independently heartbeat-checked."
            )

            st.divider()

            # ------------------------------------------
            # Machine health table
            # ------------------------------------------

            st.markdown("### Machine health status")

            display_df = latest[
                [
                    "machine_id",
                    "machine_type",
                    "failure_probability",
                    "predicted_status",
                    "risk_level",
                    "rotational_speed",
                    "torque",
                    "tool_wear",
                ]
            ].copy()

            display_df = display_df.rename(
                columns={
                    "machine_id": "Machine",
                    "machine_type": "Type",
                    "failure_probability": "Failure Risk (%)",
                    "predicted_status": "Model Prediction",
                    "risk_level": "Operational Risk",
                    "rotational_speed": "RPM",
                    "torque": "Torque (Nm)",
                    "tool_wear": "Tool Wear (min)",
                }
            )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
            )

            st.divider()

            # ------------------------------------------
            # Machine selection
            # ------------------------------------------

            st.markdown("### Individual machine analysis")

            machine_ids = sorted(
                live_df["machine_id"].dropna().unique().tolist()
            )

            selected_machine = st.selectbox(
                "Select machine",
                machine_ids,
                key="live_machine_selector",
            )

            machine_df = live_df[
                live_df["machine_id"] == selected_machine
            ].sort_values("id")

            latest_reading = machine_df.iloc[-1]

            sensor_col1, sensor_col2, sensor_col3 = st.columns(3)

            sensor_col1.metric(
                "Air Temperature",
                f"{latest_reading['air_temperature']:.2f} K",
            )

            sensor_col2.metric(
                "Process Temperature",
                f"{latest_reading['process_temperature']:.2f} K",
            )

            sensor_col3.metric(
                "Rotational Speed",
                f"{latest_reading['rotational_speed']:.0f} RPM",
            )

            sensor_col4, sensor_col5, sensor_col6 = st.columns(3)

            sensor_col4.metric(
                "Torque",
                f"{latest_reading['torque']:.2f} Nm",
            )

            sensor_col5.metric(
                "Tool Wear",
                f"{latest_reading['tool_wear']:.0f} min",
            )

            sensor_col6.metric(
                "Failure Probability",
                f"{latest_reading['failure_probability']:.2f}%",
            )

            st.divider()

            # ------------------------------------------
            # Sensor trends
            # ------------------------------------------

            st.markdown("### Sensor trends")

            trend_options = {
                "Air Temperature": "air_temperature",
                "Process Temperature": "process_temperature",
                "Rotational Speed": "rotational_speed",
                "Torque": "torque",
                "Tool Wear": "tool_wear",
            }

            selected_sensor = st.selectbox(
                "Select sensor",
                list(trend_options.keys()),
                key="live_sensor_selector",
            )

            sensor_column = trend_options[selected_sensor]

            trend_df = machine_df.tail(100).copy()

            fig = px.line(
                trend_df,
                x="id",
                y=sensor_column,
                markers=True,
                title=f"{selected_sensor} — {selected_machine}",
                labels={
                    "id": "Event Sequence",
                    sensor_column: selected_sensor,
                },
            )

            fig.update_layout(
                hovermode="x unified",
                height=380,
            )

            st.plotly_chart(fig, use_container_width=True)

            # ------------------------------------------
            # Failure risk trend
            # ------------------------------------------

            st.markdown("### Failure probability trend")

            risk_fig = px.line(
                machine_df.tail(100),
                x="id",
                y="failure_probability",
                markers=True,
                title=f"Predicted failure probability — {selected_machine}",
                labels={
                    "id": "Event Sequence",
                    "failure_probability": "Failure Probability (%)",
                },
            )

            risk_fig.add_hline(
                y=20,
                line_dash="dash",
                annotation_text="Operational alert threshold (20%)",
            )

            risk_fig.add_hline(
                y=float(latest_reading["model_threshold"]) * 100,
                line_dash="dot",
                annotation_text="Model classification threshold",
            )

            risk_fig.update_layout(height=380)

            st.plotly_chart(risk_fig, use_container_width=True)

            st.divider()

            # ------------------------------------------
            # SHAP explanation
            # ------------------------------------------


            # ------------------------------------------
            # SHAP explanation and risk alerts
            # ------------------------------------------

            st.markdown("### Latest SHAP explanation")

            probability = float(
                latest_reading["failure_probability"]
            )

            risk_level = latest_reading["risk_level"]

            # Show risk alert
            if risk_level == "HIGH":
                st.error(
                    f"🚨 HIGH RISK: {selected_machine} has a "
                    f"predicted failure probability of {probability:.2f}%."
                )

            elif risk_level == "ELEVATED":
                st.warning(
                    f"⚠️ ELEVATED RISK: {selected_machine} has a "
                    f"predicted failure probability of {probability:.2f}%."
                )

            else:
                st.success(
                    f"LOW RISK: {selected_machine} is currently "
                    f"below the operational alert threshold."
                )

            # Prediction metrics
            risk_col1, risk_col2, risk_col3 = st.columns(3)

            risk_col1.metric(
                "Failure Probability",
                f"{probability:.2f}%"
            )

            risk_col2.metric(
                "Operational Risk",
                risk_level
            )

            risk_col3.metric(
                "Model Prediction",
                latest_reading["predicted_status"]
            )

            shap_data = latest_reading.get("shap_contributions")

            if shap_data is not None and len(shap_data) > 0:

                try:
                    if isinstance(shap_data, str):
                        shap_data = json.loads(shap_data)

                    contributions = pd.DataFrame(shap_data)

                    if not contributions.empty:

                        contributions["display_feature"] = (
                            contributions["feature"].str.replace(
                                r"^(numeric|categorical)__",
                                "",
                                regex=True,
                            )
                        )

                        contributions = contributions.sort_values(
                            "shap_value",
                            key=lambda values: values.abs(),
                        )

                        # Color mapping:
                        # Red = increases failure risk
                        # Green = decreases failure risk
                        color_map = {
                            "Increases failure risk": "#EF4444",
                            "Decreases failure risk": "#22C55E",
                        }

                        shap_fig = px.bar(
                            contributions,
                            x="shap_value",
                            y="display_feature",
                            orientation="h",
                            color="direction",
                            color_discrete_map=color_map,
                            text="shap_value",
                            title=(
                                "How sensor features influence "
                                "the predicted failure risk"
                            ),
                            labels={
                                "shap_value": "SHAP contribution",
                                "display_feature": "Sensor feature",
                                "direction": "Effect on risk",
                            },
                        )

                        shap_fig.update_traces(
                            texttemplate="%{x:.5f}",
                            textposition="outside",
                            cliponaxis=False,
                        )

                        shap_fig.update_layout(
                            height=480,
                            xaxis_title="SHAP contribution",
                            yaxis_title="",
                            legend_title="Effect on failure risk",
                            hovermode="closest",
                            margin=dict(l=20, r=80, t=70, b=40),
                        )

                        st.plotly_chart(
                            shap_fig,
                            use_container_width=True,
                        )

                        st.markdown("#### Feature contribution details")

                        st.dataframe(
                            contributions[
                                [
                                    "display_feature",
                                    "shap_value",
                                    "direction",
                                ]
                            ].rename(
                                columns={
                                    "display_feature": "Feature",
                                    "shap_value": "SHAP Value",
                                    "direction": "Risk Effect",
                                }
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )

                        # SHAP validation metrics
                        st.markdown("#### Explanation validation")

                        validation_col1, validation_col2, validation_col3 = (
                            st.columns(3)
                        )

                        base_value = latest_reading.get(
                            "shap_base_value"
                        )

                        reconstructed = latest_reading.get(
                            "shap_reconstructed_probability"
                        )

                        difference = latest_reading.get(
                            "shap_additivity_difference"
                        )

                        validation_col1.metric(
                            "SHAP Base Value",
                            (
                                f"{float(base_value) * 100:.3f}%"
                                if pd.notna(base_value)
                                else "N/A"
                            ),
                        )

                        validation_col2.metric(
                            "Reconstructed Probability",
                            (
                                f"{float(reconstructed) * 100:.3f}%"
                                if pd.notna(reconstructed)
                                else "N/A"
                            ),
                        )

                        validation_col3.metric(
                            "Additivity Difference",
                            (
                                f"{float(difference):.2e}"
                                if pd.notna(difference)
                                else "N/A"
                            ),
                        )

                        st.caption(
                            "Positive SHAP contributions increase the "
                            "model's predicted failure probability; "
                            "negative contributions decrease it. "
                            "SHAP explains model behavior, not physical "
                            "causation."
                        )

                    else:
                        st.info("No SHAP contributions available.")

                except Exception as error:
                    st.warning(
                        f"Unable to display SHAP explanation: {error}"
                    )

            else:
                st.info(
                    "No SHAP explanation was generated for this reading. "
                    "The system generates explanations when failure "
                    "probability reaches the operational 20% threshold."
                )

            st.divider()

            # ------------------------------------------
            # Recent event history
            # ------------------------------------------

            st.markdown("### Recent sensor event history")

            history_df = live_df.head(50).copy()

            history_df["failure_probability"] = (
                history_df["failure_probability"].round(2)
            )

            st.dataframe(
                history_df[
                    [
                        "event_timestamp",
                        "machine_id",
                        "machine_type",
                        "failure_probability",
                        "predicted_status",
                        "risk_level",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download live monitoring data",
                data=live_df.to_csv(index=False).encode("utf-8"),
                file_name="edgeops_live_monitoring.csv",
                mime="text/csv",
            )

            st.caption(
                "Dashboard refreshes every 5 seconds. "
                "SHAP contributions explain model behavior, "
                "not physical causation."
            )

        except Exception as error:
            st.error(f"Unable to load live monitoring data: {error}")

    live_monitoring_view()

# ==================================================
# PAGE 9 — HISTORICAL RISK INTELLIGENCE
# ==================================================

elif page == "Historical Risk Intelligence":




    st.subheader("Historical Risk Intelligence")
    st.caption(
        "Historical machine risk transitions, failure probability "
        "trends and operational alert history."
    )

    def load_historical_data():
        """Load historical data through the FastAPI backend."""

        risk_response = get_risk_history(limit=2000)
        readings_response = get_readings(limit=2000)

        risk_events = pd.DataFrame(
            risk_response.get("risk_history", [])
        )

        readings = pd.DataFrame(
            readings_response.get("readings", [])
        )

        return risk_events, readings


    @st.fragment(run_every="10s")
    def historical_risk_view():

        try:

            risk_events, readings = load_historical_data()

            if readings.empty:
                st.info("Waiting for machine sensor readings.")
                return

            # --------------------------------------
            # Filters
            # --------------------------------------

            machine_options = ["All Machines"] + sorted(
                readings["machine_id"].dropna().unique().tolist()
            )

            filter_col1, filter_col2 = st.columns(2)

            with filter_col1:
                selected_machine = st.selectbox(
                    "Filter by machine",
                    machine_options,
                    key="historical_machine_filter",
                )

            with filter_col2:
                risk_options = [
                    "All Risks",
                    "LOW",
                    "ELEVATED",
                    "HIGH",
                ]

                selected_risk = st.selectbox(
                    "Filter by risk level",
                    risk_options,
                    key="historical_risk_filter",
                )

            if selected_machine != "All Machines":
                readings = readings[
                    readings["machine_id"] == selected_machine
                ]

                risk_events = risk_events[
                    risk_events["machine_id"] == selected_machine
                ]

            if selected_risk != "All Risks":
                readings = readings[
                    readings["risk_level"] == selected_risk
                ]

                risk_events = risk_events[
                    risk_events["current_risk"] == selected_risk
                ]

            # --------------------------------------
            # KPI metrics
            # --------------------------------------

            st.markdown("### Historical overview")

            total_events = len(risk_events)

            elevated_alerts = (
                (risk_events["current_risk"] == "ELEVATED").sum()
                if not risk_events.empty else 0
            )

            high_alerts = (
                (risk_events["current_risk"] == "HIGH").sum()
                if not risk_events.empty else 0
            )

            monitored_machines = readings["machine_id"].nunique()

            k1, k2, k3, k4 = st.columns(4)

            k1.metric("Risk Transitions", total_events)
            k2.metric("Elevated Events", int(elevated_alerts))
            k3.metric("High-Risk Events", int(high_alerts))
            k4.metric("Machines Monitored", monitored_machines)

            st.divider()


            # --------------------------------------
            # Failure probability trends
            # --------------------------------------

            st.markdown("### Machine failure probability over time")

            if not readings.empty:

                trend_df = readings.copy()

                # Convert probabilities into percentages
                trend_df["failure_probability"] = (
                    pd.to_numeric(
                        trend_df["failure_probability"],
                        errors="coerce",
                    ) * 100
                )

                # Use actual event timestamps
                trend_df["plot_timestamp"] = pd.to_datetime(
                    trend_df["event_timestamp"],
                    errors="coerce",
                    utc=True,
                )

                # Fall back to database receipt time
                missing_timestamp = trend_df["plot_timestamp"].isna()

                trend_df.loc[
                    missing_timestamp, "plot_timestamp"
                ] = pd.to_datetime(
                    trend_df.loc[
                        missing_timestamp, "received_at"
                    ],
                    errors="coerce",
                    utc=True,
                )

                trend_df = trend_df.dropna(
                    subset=[
                        "plot_timestamp",
                        "failure_probability",
                    ]
                ).sort_values("plot_timestamp")

                if trend_df.empty:
                    st.warning(
                        "No valid timestamps are available for plotting."
                    )

                else:

                    # Obtain the model classification threshold
                    model_threshold = (
                        pd.to_numeric(
                            trend_df["model_threshold"],
                            errors="coerce",
                        ).dropna()
                    )

                    threshold_pct = (
                        float(model_threshold.iloc[0]) * 100
                        if not model_threshold.empty
                        else 52.82
                    )

                    trend_fig = px.line(
                        trend_df,
                        x="plot_timestamp",
                        y="failure_probability",
                        color="machine_id",
                        markers=True,
                        title="Machine failure probability over time",
                        labels={
                            "plot_timestamp": "Timestamp",
                            "failure_probability": "Failure probability (%)",
                            "machine_id": "Machine",
                        },
                    )

                    # ----------------------------------
                    # Risk zones
                    # ----------------------------------

                    trend_fig.add_hrect(
                        y0=0,
                        y1=20,
                        fillcolor="#22C55E",
                        opacity=0.08,
                        line_width=0,
                        annotation_text="LOW RISK",
                        annotation_position="top left",
                    )

                    trend_fig.add_hrect(
                        y0=20,
                        y1=threshold_pct,
                        fillcolor="#F59E0B",
                        opacity=0.09,
                        line_width=0,
                        annotation_text="ELEVATED RISK",
                        annotation_position="top left",
                    )

                    trend_fig.add_hrect(
                        y0=threshold_pct,
                        y1=100,
                        fillcolor="#EF4444",
                        opacity=0.07,
                        line_width=0,
                        annotation_text="HIGH RISK",
                        annotation_position="top left",
                    )

                    # Operational alert threshold
                    trend_fig.add_hline(
                        y=20,
                        line_dash="dash",
                        line_color="#F59E0B",
                        annotation_text="Operational threshold (20%)",
                    )

                    # Model classification threshold
                    trend_fig.add_hline(
                        y=threshold_pct,
                        line_dash="dot",
                        line_color="#EF4444",
                        annotation_text=(
                            f"Model threshold ({threshold_pct:.2f}%)"
                        ),
                    )

                    # ----------------------------------
                    # Risk transition markers
                    # ----------------------------------

                    if not risk_events.empty:

                        transition_df = risk_events.copy()

                        transition_df["plot_timestamp"] = pd.to_datetime(
                            transition_df["event_timestamp"],
                            errors="coerce",
                            utc=True,
                        )

                        missing_transition_time = (
                            transition_df["plot_timestamp"].isna()
                        )

                        transition_df.loc[
                            missing_transition_time, "plot_timestamp"
                        ] = pd.to_datetime(
                            transition_df.loc[
                                missing_transition_time, "recorded_at"
                            ],
                            errors="coerce",
                            utc=True,
                        )

                        transition_df["failure_probability"] = (
                            pd.to_numeric(
                                transition_df["failure_probability"],
                                errors="coerce",
                            ) * 100
                        )

                        transition_df = transition_df.dropna(
                            subset=[
                                "plot_timestamp",
                                "failure_probability",
                            ]
                        )

                        if not transition_df.empty:

                            transition_fig = px.scatter(
                                transition_df,
                                x="plot_timestamp",
                                y="failure_probability",
                                color="current_risk",
                                symbol="event_type",
                                hover_data=[
                                    "machine_id",
                                    "previous_risk",
                                    "current_risk",
                                    "event_type",
                                ],
                                color_discrete_map={
                                    "LOW": "#22C55E",
                                    "ELEVATED": "#F59E0B",
                                    "HIGH": "#EF4444",
                                },
                                title="Risk transition events",
                            )

                            for trace in transition_fig.data:
                                trend_fig.add_trace(trace)

                            trend_fig.update_traces(
                                selector=dict(mode="markers"),
                                marker=dict(
                                    size=13,
                                    line=dict(
                                        width=2,
                                        color="white",
                                    ),
                                ),
                            )

                    trend_fig.update_layout(
                        height=550,
                        hovermode="x unified",
                        yaxis=dict(
                            title="Failure probability (%)",
                            range=[0, 105],
                        ),
                        xaxis_title="Event timestamp",
                        legend_title="Machine / Risk level",
                    )

                    st.plotly_chart(
                        trend_fig,
                        use_container_width=True,
                    )

                    st.caption(
                        "Circles indicate sensor readings. Larger markers "
                        "indicate recorded risk transitions. Risk zones "
                        "show operational and model classification thresholds."
                    )

            else:
                st.info("No machine readings available for plotting.")





            # --------------------------------------
            # Machine risk comparison
            # --------------------------------------

            st.markdown("### Current machine risk comparison")

            if selected_machine == "All Machines":

                latest = (
                    readings.sort_values("id")
                    .groupby("machine_id")
                    .tail(1)
                )

            else:

                latest = (
                    readings.sort_values("id")
                    .groupby("machine_id")
                    .tail(1)
                )

            if not latest.empty:

                comparison_df = latest.copy()

                comparison_df["failure_probability"] = (
                    comparison_df["failure_probability"] * 100
                )

                comparison_fig = px.bar(
                    comparison_df,
                    x="machine_id",
                    y="failure_probability",
                    color="risk_level",
                    color_discrete_map={
                        "LOW": "#22C55E",
                        "ELEVATED": "#F59E0B",
                        "HIGH": "#EF4444",
                    },
                    text="failure_probability",
                    title="Latest predicted failure probability",
                    labels={
                        "machine_id": "Machine",
                        "failure_probability": "Failure probability (%)",
                        "risk_level": "Risk level",
                    },
                )

                comparison_fig.update_traces(
                    texttemplate="%{y:.2f}%",
                    textposition="outside",
                )

                comparison_fig.update_layout(height=400)

                st.plotly_chart(
                    comparison_fig,
                    use_container_width=True,
                )

            st.divider()

            # --------------------------------------
            # Risk transition timeline
            # --------------------------------------

            st.markdown("### Risk transition timeline")

            if risk_events.empty:

                st.info(
                    "No historical risk transitions recorded yet. "
                    "Transitions will appear when a machine changes "
                    "risk level."
                )

            else:

                timeline = risk_events.sort_values("id").copy()

                timeline["transition"] = (
                    timeline["previous_risk"]
                    .fillna("NEW")
                    + " → "
                    + timeline["current_risk"]
                )

                timeline_fig = px.scatter(
                    timeline,
                    x="id",
                    y="machine_id",
                    color="current_risk",
                    symbol="event_type",
                    hover_data=[
                        "transition",
                        "failure_probability",
                        "event_timestamp",
                        "event_type",
                    ],
                    color_discrete_map={
                        "LOW": "#22C55E",
                        "ELEVATED": "#F59E0B",
                        "HIGH": "#EF4444",
                    },
                    title="Machine risk transition timeline",
                )

                timeline_fig.update_layout(height=400)

                st.plotly_chart(
                    timeline_fig,
                    use_container_width=True,
                )

            st.divider()

            # --------------------------------------
            # Historical alert log
            # --------------------------------------

            st.markdown("### Historical alert log")

            alerts = risk_events[
                risk_events["event_type"].isin(
                    [
                        "ELEVATED_RISK_ALERT",
                        "HIGH_RISK_ALERT",
                    ]
                )
            ].copy() if not risk_events.empty else pd.DataFrame()

            if alerts.empty:

                st.info("No historical risk alerts recorded yet.")

            else:

                alerts["failure_probability"] = (
                    alerts["failure_probability"] * 100
                ).round(2)

                alert_display = alerts[
                    [
                        "recorded_at",
                        "machine_id",
                        "previous_risk",
                        "current_risk",
                        "failure_probability",
                        "event_type",
                    ]
                ].rename(
                    columns={
                        "recorded_at": "Recorded At",
                        "machine_id": "Machine",
                        "previous_risk": "Previous Risk",
                        "current_risk": "Current Risk",
                        "failure_probability": "Failure Probability (%)",
                        "event_type": "Alert Type",
                    }
                )

                st.dataframe(
                    alert_display,
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "Download historical alerts",
                    data=alert_display.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="edgeops_historical_alerts.csv",
                    mime="text/csv",
                )

            st.divider()

            # --------------------------------------
            # Full transition history
            # --------------------------------------

            st.markdown("### Complete risk transition history")

            if not risk_events.empty:

                history_display = risk_events[
                    [
                        "event_timestamp",
                        "machine_id",
                        "previous_risk",
                        "current_risk",
                        "failure_probability",
                        "event_type",
                    ]
                ].copy()

                history_display["failure_probability"] = (
                    history_display["failure_probability"] * 100
                ).round(2)

                st.dataframe(
                    history_display,
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "Download risk transition history",
                    data=history_display.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="edgeops_risk_history.csv",
                    mime="text/csv",
                )

        except Exception as error:

            st.error(
                f"Unable to load historical risk intelligence: {error}"
            )

    historical_risk_view()


elif page == "AI Maintenance Assistant":

    from urllib.request import Request, urlopen
    from urllib.error import HTTPError, URLError
    from urllib.parse import quote

    st.title("AI Maintenance Assistant")
    st.caption("Gemini + LangGraph + SHAP + RAG")

    st.divider()

    # ------------------------------------------
    # Initialize machine-specific chat history
    # ------------------------------------------

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = {}

    try:
        machines_response = get_machines()
        machines = machines_response.get("machines", [])

        if not machines:
            st.warning("No machines available.")

        else:
            machine_lookup = {
                machine["machine_id"]: machine
                for machine in machines
            }

            machine_ids = list(machine_lookup.keys())

            selected_machine = st.selectbox(
                "Select Machine",
                machine_ids,
                key="ai_selected_machine"
            )

            machine = machine_lookup[selected_machine]

            # --------------------------------------
            # Current machine health
            # --------------------------------------

            st.subheader("Current Machine Health")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Failure Probability",
                f"{machine.get('failure_probability', 0) * 100:.2f}%"
            )

            col2.metric(
                "Risk Level",
                machine.get("risk_level", "Unknown")
            )

            col3.metric(
                "Predicted Status",
                machine.get("predicted_status", "Unknown")
            )

            st.divider()

            # --------------------------------------
            # Machine-specific conversation
            # --------------------------------------

            if selected_machine not in st.session_state["ai_chat_history"]:
                st.session_state["ai_chat_history"][selected_machine] = []

            chat_history = st.session_state["ai_chat_history"][selected_machine]

            st.subheader(f"Chat with EdgeOps AI — {selected_machine}")

            clear_col, count_col = st.columns([1, 2])

            with clear_col:
                if st.button("Clear Conversation"):
                    st.session_state["ai_chat_history"][selected_machine] = []
                    st.rerun()

            with count_col:
                st.caption(f"{len(chat_history)} messages in this conversation")

            # --------------------------------------
            # Display previous messages
            # --------------------------------------

            for message in chat_history:

                with st.chat_message(message["role"]):

                    st.markdown(message["content"])

                    if message["role"] == "assistant":

                        sources = message.get("sources", [])

                        if sources:
                            with st.expander("Supporting Maintenance Documentation"):
                                for source in sources:
                                    st.markdown(
                                        f"- **{source.get('filename', 'Unknown')}** "
                                        f"— Page {source.get('page', 'Unknown')}"
                                    )

            st.divider()

            # --------------------------------------
            # New question
            # --------------------------------------

            question = st.text_area(
                "Ask a question about this machine",
                placeholder=(
                    "Why is this machine at high risk? "
                    "Explain its SHAP contributions and recommend "
                    "maintenance actions."
                ),
                height=100,
                key="ai_new_question"
            )

            if st.button(
                "Send to EdgeOps AI",
                type="primary",
                use_container_width=True
            ):

                if not question.strip():

                    st.warning("Please enter a question.")

                else:

                    api_url = os.getenv(
                        "EDGEOPS_API_URL",
                        "http://host.docker.internal:8000"
                    )

                    endpoint = (
                        f"{api_url}/machines/"
                        f"{quote(selected_machine, safe='')}/ask"
                    )


                    # Include compact conversation context
                    recent_history = chat_history[-4:]

                    conversation_context = ""

                    for previous_message in recent_history:
                        role = previous_message["role"].upper()

                        # Limit each previous message to 120 characters
                        content = previous_message["content"][:120]

                        conversation_context += (
                            f"{role}: {content}\n"
                        )

                    contextual_question = (
                        f"Continue the conversation about {selected_machine}.\n"
                        f"PREVIOUS CONVERSATION:\n{conversation_context}\n"
                        f"CURRENT USER QUESTION:\n{question}\n\n"
                        "Use previous messages as context. "
                        "Retrieve fresh machine health data when needed."
                    )

                    # Respect FastAPI's 2000-character limit
                    contextual_question = contextual_question[:1900]

                    payload = json.dumps({
                        "question": contextual_question
                    }).encode("utf-8")

                    request = Request(
                        endpoint,
                        data=payload,
                        headers={
                            "Content-Type": "application/json"
                        },
                        method="POST"
                    )

                    try:

                        with st.spinner(
                            "Gemini is analyzing your question..."
                        ):

                            with urlopen(request, timeout=180) as response:

                                result = json.loads(
                                    response.read().decode("utf-8")
                                )

                        answer = result.get(
                            "answer",
                            "No answer returned."
                        )

                        # Save user and assistant messages
                        chat_history.append({
                            "role": "user",
                            "content": question
                        })

                        chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": result.get("sources", [])
                        })

                        st.session_state["ai_chat_history"][selected_machine] = (
                            chat_history
                        )

                        st.rerun()

                    except HTTPError as error:

                        st.error(
                            f"API error {error.code}: "
                            f"{error.read().decode('utf-8')}"
                        )

                    except URLError as error:

                        st.error(
                            f"Connection error: {error.reason}"
                        )

                    except Exception as error:

                        st.error(
                            f"AI analysis failed: {error}"
                        )

    except Exception as error:

        st.error(
            f"Unable to load AI Assistant: {error}"
        )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()
st.caption(
    "EdgeOps AI | Educational predictive-maintenance prototype | "
    "UCI AI4I 2020 dataset"
)
