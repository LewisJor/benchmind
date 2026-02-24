"""System Health — Model monitoring, drift status, and API metrics."""

import streamlit as st
import httpx

st.set_page_config(page_title="System Health | BenchMind", layout="wide")
st.title("System Health")
st.caption("Monitor model performance, data freshness, and system status")

API_BASE = "http://localhost:8000/api/v1"
MLFLOW_BASE = "http://localhost:5000"

# API Health
st.subheader("API Status")
try:
    resp = httpx.get(f"{API_BASE}/health", timeout=5.0)
    resp.raise_for_status()
    health = resp.json()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Status", health.get("status", "unknown"))
    with col2:
        st.metric("Version", health.get("version", "unknown"))
    with col3:
        st.metric("Model Version", health.get("model_version", "unknown"))
except httpx.ConnectError:
    st.error("API is not running. Start with `make serve`")
except Exception as e:
    st.error(f"Health check failed: {e}")

st.divider()

# MLflow Status
st.subheader("MLflow Experiment Tracking")
try:
    mlflow_resp = httpx.get(f"{MLFLOW_BASE}/api/2.0/mlflow/experiments/search", timeout=5.0)
    if mlflow_resp.status_code == 200:
        experiments = mlflow_resp.json().get("experiments", [])
        st.success(f"MLflow connected: {len(experiments)} experiments")
        if experiments:
            for exp in experiments:
                st.write(f"- **{exp.get('name', 'unknown')}** (ID: {exp.get('experiment_id')})")
    else:
        st.warning("MLflow responded but returned unexpected status")
except httpx.ConnectError:
    st.warning("MLflow is not running. Start with `docker compose up mlflow`")
except Exception as e:
    st.warning(f"MLflow check failed: {e}")

st.divider()

# Model Performance
st.subheader("xG Model Performance")
st.info(
    "Model performance metrics will be displayed here after training. "
    "Run `make train` to train the xG model."
)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Log-Loss", "—", help="Lower is better. Target: < 0.20")
with col2:
    st.metric("ROC-AUC", "—", help="Higher is better. Target: > 0.80")
with col3:
    st.metric("Brier Score", "—", help="Lower is better")
with col4:
    st.metric("Max Calibration Error", "—", help="Target: < 2% per decile")

st.divider()

# Data Freshness
st.subheader("Data Freshness")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Last NHL API Pull", "—")
with col2:
    st.metric("Last MoneyPuck Update", "—")
with col3:
    st.metric("Feature Store Age", "—")

st.divider()

# Drift Detection
st.subheader("Drift Detection (Evidently)")
st.info(
    "Drift monitoring will be active after the first model deployment. "
    "Evidently monitors feature distributions and prediction drift."
)

drift_status = {
    "Feature Drift": "Not monitored",
    "Prediction Drift": "Not monitored",
    "Data Quality": "Not monitored",
}
for metric, status in drift_status.items():
    st.write(f"**{metric}:** {status}")

st.divider()

# Infrastructure
st.subheader("Infrastructure")
services = {
    "PostgreSQL + pgvector": ("localhost:5432", "Database"),
    "MinIO (S3)": ("localhost:9000", "Object Storage"),
    "MLflow": ("localhost:5000", "Experiment Tracking"),
    "BenchMind API": ("localhost:8000", "REST API"),
    "Streamlit Dashboard": ("localhost:8501", "Analytics UI"),
}

for name, (endpoint, role) in services.items():
    try:
        port = int(endpoint.split(":")[1])
        # Simple port check
        httpx.get(f"http://{endpoint}", timeout=2.0)
        st.write(f"**{name}** ({role}): Running at {endpoint}")
    except Exception:
        st.write(f"**{name}** ({role}): Not available at {endpoint}")
