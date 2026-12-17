import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
GRAPH_DIR = ROOT / "graphs"

TARGET_BER = 0.01

EFFICIENCY = {
    "Outage": 0,
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

COLORS = {
    "Outage": "#F87171",
    "BPSK": "#38BDF8",
    "QPSK": "#34D399",
    "16QAM": "#A78BFA"
}

METHOD_COLORS = {
    "Fixed BPSK": "#64748B",
    "Fixed QPSK": "#94A3B8",
    "Fixed 16QAM": "#CBD5E1",
    "SNR-Based Adaptive": "#FBBF24",
    "AI-Based Adaptive": "#22D3EE",
    "BER-Constrained Oracle": "#A78BFA"
}

st.set_page_config(
    page_title="ADAPT | Intelligent Communication",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# PROFESSIONAL INTERFACE
# ==========================================================

st.markdown("""
<style>

:root {
    --background: #080E1A;
    --panel: #101B2D;
    --border: #23344B;
    --primary: #22D3EE;
    --text: #E2E8F0;
    --muted: #94A3B8;
}

.stApp {
    background: #080E1A;
    color: #E2E8F0;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1600px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #101B2D;
    border-right: 1px solid #23344B;
}

h1, h2, h3, h4 {
    color: #F1F5F9 !important;
    font-weight: 600 !important;
    letter-spacing: -0.5px;
}

p, label {
    color: #CBD5E1;
}

.hero {
    background: linear-gradient(
        120deg,
        #101F35 0%,
        #101B2D 55%,
        #102B38 100%
    );
    border: 1px solid #29445D;
    border-radius: 18px;
    padding: 35px;
    margin-bottom: 25px;
}

.hero-label {
    color: #22D3EE;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 15px;
}

.hero-title {
    font-size: 38px;
    font-weight: 750;
    color: #F8FAFC;
    letter-spacing: -1.4px;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 17px;
    color: #94A3B8;
    margin-top: 12px;
    line-height: 1.6;
}

.hero-footer {
    margin-top: 25px;
    font-size: 12px;
    color: #67E8F9;
    letter-spacing: 1px;
}

.kpi-card {
    background: #101B2D;
    border: 1px solid #23344B;
    border-radius: 13px;
    padding: 20px;
    min-height: 145px;
    margin-bottom: 12px;
}

.kpi-label {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.kpi-value {
    color: #F8FAFC;
    font-size: 32px;
    font-weight: 700;
    margin-top: 12px;
    letter-spacing: -1px;
}

.kpi-description {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 10px;
}

.section-number {
    color: #22D3EE;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-top: 30px;
}

.section-title {
    color: #F1F5F9;
    font-size: 25px;
    font-weight: 650;
    margin-top: 5px;
    margin-bottom: 6px;
}

.section-description {
    color: #94A3B8;
    font-size: 13px;
    margin-bottom: 20px;
}

.prediction-card {
    background: #101B2D;
    border: 1px solid #22D3EE;
    border-radius: 14px;
    padding: 25px;
    text-align: center;
    margin-bottom: 15px;
}

.prediction-label {
    font-size: 11px;
    letter-spacing: 2px;
    color: #94A3B8;
}

.prediction-value {
    font-size: 48px;
    font-weight: 750;
    margin: 12px 0;
}

.status-line {
    background: #101B2D;
    border: 1px solid #23344B;
    border-radius: 9px;
    padding: 13px 18px;
    color: #CBD5E1;
    font-size: 12px;
    margin-bottom: 20px;
}

.status-dot {
    color: #34D399;
    font-size: 15px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #23344B !important;
    border-radius: 12px !important;
}

.stButton > button,
.stDownloadButton > button {
    background: #14263B;
    color: #E2E8F0;
    border: 1px solid #29445D;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #22D3EE;
    color: #22D3EE;
}

[data-testid="stMetric"] {
    background: #101B2D;
    border: 1px solid #23344B;
    border-radius: 10px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #22D3EE;
}

[data-testid="stDataFrame"] {
    border: 1px solid #23344B;
    border-radius: 8px;
}

hr {
    border-color: #23344B !important;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 30px;
    line-height: 1.8;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


@st.cache_data
def load_json(path, modified_time):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path, modified_time):
    return pd.read_csv(path)


def read_json(path):
    return load_json(path, path.stat().st_mtime)


def read_csv(path):
    return load_csv(path, path.stat().st_mtime)


required_files = {
    "Model": MODEL_DIR / "final_modulation_model.pkl",
    "Metadata": MODEL_DIR / "final_model_metadata.json",
    "External Metrics": RESULTS_DIR / "external_test_metrics.json",
    "System Metrics": RESULTS_DIR / "adaptive_system_metrics.json",
    "Comparison Metrics": RESULTS_DIR / "final_comparison_metrics.json",
    "Comparison Data": RESULTS_DIR / "communication_performance_comparison.csv",
    "Adaptive Data": RESULTS_DIR / "adaptive_system_results.csv",
    "Channel Data": RESULTS_DIR / "adaptive_channel_comparison.csv",
    "External Data": RESULTS_DIR / "external_test_predictions.csv",
    "Detailed Comparison": RESULTS_DIR / "communication_comparison_detailed.csv",
    "SNR Comparison": RESULTS_DIR / "snr_goodput_comparison.csv"
}

missing = [
    str(path.relative_to(ROOT))
    for path in required_files.values()
    if not path.exists()
]

if missing:

    st.error("Required research outputs are unavailable.")

    for filename in missing:
        st.code(filename)

    st.stop()

try:

    model_path = required_files["Model"]

    model = load_model(
        model_path,
        model_path.stat().st_mtime
    )

    metadata = read_json(required_files["Metadata"])

    external_metrics = read_json(
        required_files["External Metrics"]
    )

    system_metrics = read_json(
        required_files["System Metrics"]
    )

    comparison_metrics = read_json(
        required_files["Comparison Metrics"]
    )

    comparison_df = read_csv(
        required_files["Comparison Data"]
    )

    adaptive_df = read_csv(
        required_files["Adaptive Data"]
    )

    channel_df = read_csv(
        required_files["Channel Data"]
    )

    external_df = read_csv(
        required_files["External Data"]
    )

    detailed_df = read_csv(
        required_files["Detailed Comparison"]
    )

    snr_df = read_csv(
        required_files["SNR Comparison"]
    )

except Exception as error:

    st.error(f"Unable to load project outputs: {error}")
    st.stop()

# ==========================================================
# UTILITY FUNCTIONS
# ==========================================================

def number(value, decimals=4):

    try:

        if value is None or not np.isfinite(float(value)):
            return "N/A"

        return f"{float(value):,.{decimals}f}"

    except (ValueError, TypeError):
        return "N/A"


def percentage(value):

    try:

        if value is None or not np.isfinite(float(value)):
            return "N/A"

        return f"{float(value) * 100:.2f}%"

    except (ValueError, TypeError):
        return "N/A"


def kpi(label, value, description):

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-description">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section(index, title, description):

    st.markdown(
        f"""
        <div class="section-number">
            SECTION / {index}
        </div>
        <div class="section-title">
            {title}
        </div>
        <div class="section-description">
            {description}
        </div>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig, height=350):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101B2D",
        plot_bgcolor="#101B2D",
        font=dict(
            family="Arial",
            color="#CBD5E1",
            size=12
        ),
        title_font=dict(
            size=16,
            color="#F1F5F9"
        ),
        height=height,
        margin=dict(
            l=25,
            r=25,
            t=65,
            b=30
        ),
        legend=dict(
            orientation="h",
            y=-0.23,
            x=0,
            bgcolor="rgba(0,0,0,0)"
        ),
        hoverlabel=dict(
            bgcolor="#17263C",
            font_color="#F8FAFC"
        )
    )

    fig.update_xaxes(
        gridcolor="#23344B",
        zerolinecolor="#23344B"
    )

    fig.update_yaxes(
        gridcolor="#23344B",
        zerolinecolor="#23344B"
    )

    return fig


def show_chart(fig, key, height=350):

    st.plotly_chart(
        style_chart(fig, height),
        use_container_width=True,
        key=key,
        config={
            "displaylogo": False,
            "responsive": True,
            "toImageButtonOptions": {
                "format": "png",
                "scale": 3
            }
        }
    )


def comparison_chart(
    column,
    title,
    ylabel,
    percent=False,
    logarithmic=False
):

    data = comparison_df[
        ["Method", column]
    ].dropna().copy()

    if percent:
        data[column] *= 100

    if logarithmic:

        data["Plot_Value"] = data[column].clip(
            lower=1e-8
        )

        y_column = "Plot_Value"

    else:
        y_column = column

    fig = px.bar(
        data,
        x="Method",
        y=y_column,
        color="Method",
        color_discrete_map=METHOD_COLORS,
        title=title,
        custom_data=[column],
        labels={
            y_column: ylabel,
            "Method": ""
        }
    )

    fig.update_traces(
        marker_line_width=0,
        hovertemplate=(
            "%{x}<br>"
            "Value: %{customdata[0]:.6f}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        showlegend=False,
        bargap=0.35
    )

    fig.update_xaxes(
        tickangle=-25
    )

    if logarithmic:

        fig.update_yaxes(type="log")

        fig.add_hline(
            y=TARGET_BER,
            line_dash="dash",
            line_color="#F87171",
            annotation_text="Target BER"
        )

    return fig


def display_saved_graph(filename):

    path = GRAPH_DIR / filename

    if path.exists():

        st.image(
            str(path),
            use_container_width=True
        )

    else:

        st.caption(
            f"Graph unavailable: {filename}"
        )


# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="hero">

    <div class="hero-label">
        ADAPT / WIRELESS INTELLIGENCE RESEARCH PLATFORM
    </div>

    <div class="hero-title">
        AI-Driven Adaptive Digital<br>
        Communication System
    </div>

    <div class="hero-subtitle">
        Intelligent Channel Estimation and Modulation
        Optimization
    </div>

    <div class="hero-footer">
        MACHINE LEARNING &nbsp; / &nbsp;
        WIRELESS COMMUNICATION &nbsp; / &nbsp;
        SIGNAL PROCESSING
    </div>

</div>
""", unsafe_allow_html=True)

st.markdown(
    """
    <div class="status-line">
        <span class="status-dot">●</span>
        &nbsp; MODEL LOADED
        &nbsp;&nbsp; | &nbsp;&nbsp;
        RANDOM FOREST
        &nbsp;&nbsp; | &nbsp;&nbsp;
        RAYLEIGH + DEEPMIMO
        &nbsp;&nbsp; | &nbsp;&nbsp;
        TARGET BER: 10⁻²
        &nbsp;&nbsp; | &nbsp;&nbsp;
        SIMULATION ENVIRONMENT
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# SECTION 01 — EXECUTIVE PERFORMANCE OVERVIEW
# ==========================================================

section(
    "01",
    "System Performance Overview",
    "Key research indicators from held-out DeepMIMO "
    "evaluation and integrated communication simulation."
)

c1, c2, c3, c4 = st.columns(4)

with c1:

    kpi(
        "External Test Accuracy",
        percentage(external_metrics["accuracy"]),
        "Held-out DeepMIMO scenarios"
    )

with c2:

    kpi(
        "Macro F1-Score",
        number(external_metrics["macro_f1"]),
        "Class-balanced model evaluation"
    )

with c3:

    kpi(
        "BER Compliance",
        percentage(
            external_metrics["ber_compliance_rate"]
        ),
        "Among active external transmissions"
    )

with c4:

    kpi(
        "Estimated Goodput",
        number(external_metrics["estimated_goodput"]),
        "Correct bits per channel use"
    )

c1, c2, c3, c4 = st.columns(4)

with c1:

    kpi(
        "Integrated System BER",
        number(system_metrics["Overall_BER"], 6),
        "AWGN, Rayleigh and Rician"
    )

with c2:

    kpi(
        "Spectral Efficiency",
        number(
            system_metrics["Mean_Spectral_Efficiency"],
            3
        ),
        "Nominal bits per symbol"
    )

with c3:

    kpi(
        "External Test Samples",
        number(external_metrics["test_samples"], 0),
        "DeepMIMO test partition"
    )

with c4:

    kpi(
        "Simulation Scenarios",
        number(system_metrics["Total_Scenarios"], 0),
        "Integrated system evaluation"
    )

# ==========================================================
# SECTION 02 — INTERACTIVE AI CONTROL PANEL
# ==========================================================

section(
    "02",
    "Intelligent Modulation Control Panel",
    "Interactive inference using receiver-observable "
    "channel characteristics."
)

left, right = st.columns([1, 1.35])

with left:

    with st.container(border=True):

        st.markdown("### Channel Configuration")

        estimated_snr = st.slider(
            "Estimated Signal-to-Noise Ratio (dB)",
            min_value=-10.0,
            max_value=45.0,
            value=15.0,
            step=0.5
        )

        channel_cv = st.slider(
            "Channel Gain Variation (CV)",
            min_value=0.0,
            max_value=3.0,
            value=0.52,
            step=0.01
        )

        normalized_mean = (
            1 / np.sqrt(1 + channel_cv ** 2)
        )

        normalized_std = (
            channel_cv
            / np.sqrt(1 + channel_cv ** 2)
        )

        features = {
            "Estimated_SNR_dB": estimated_snr,
            "Normalized_Channel_Gain_Mean": normalized_mean,
            "Normalized_Channel_Gain_Std": normalized_std,
            "Channel_Gain_CV": channel_cv
        }

        input_df = pd.DataFrame(
            [features],
            columns=metadata["features"]
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Normalized Gain",
            number(normalized_mean)
        )

        c2.metric(
            "Normalized Deviation",
            number(normalized_std)
        )

        st.caption(
            "Channel features remain mathematically "
            "consistent as the input parameters change."
        )

        st.dataframe(
            input_df.T.rename(
                columns={0: "Value"}
            ).round(5),
            use_container_width=True
        )

with right:

    with st.container(border=True):

        prediction = str(
            model.predict(input_df)[0]
        )

        probabilities = model.predict_proba(
            input_df
        )[0]

        confidence = float(
            probabilities.max()
        )

        prediction_color = COLORS.get(
            prediction,
            "#22D3EE"
        )

        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-label">
                    AI SELECTED MODULATION
                </div>
                <div class="prediction-value"
                     style="color:{prediction_color}">
                    {prediction}
                </div>
                <div style="color:#94A3B8;font-size:13px">
                    Model probability:
                    {confidence * 100:.2f}%
                    &nbsp; | &nbsp;
                    {EFFICIENCY[prediction]} bits/symbol
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        probability_df = pd.DataFrame({
            "Modulation": model.classes_,
            "Probability": probabilities * 100
        })

        fig = px.bar(
            probability_df,
            x="Probability",
            y="Modulation",
            orientation="h",
            color="Modulation",
            color_discrete_map=COLORS,
            title="Modulation Decision Distribution"
        )

        fig.update_layout(showlegend=False)

        fig.update_xaxes(
            range=[0, 100],
            title="Model probability (%)"
        )

        fig.update_yaxes(title="")

        show_chart(
            fig,
            "prediction_probability",
            280
        )

        if prediction == "Outage":

            st.warning(
                "Transmission suspension recommended "
                "by the model."
            )

        else:

            st.success(
                f"{prediction} selected for the "
                "specified channel conditions."
            )

st.caption(
    "Predictions update automatically. Model probabilities "
    "are not calibrated reliability estimates. "
    "Actual BER cannot be established from these inputs alone."
)

# ==========================================================
# SECTION 03 — SYSTEM ARCHITECTURE
# ==========================================================

section(
    "03",
    "Communication System Architecture",
    "End-to-end signal processing and intelligent "
    "modulation decision pipeline."
)

with st.container(border=True):

    st.graphviz_chart("""
    digraph AdaptiveSystem {

        rankdir=LR;

        graph [
            bgcolor="#101B2D",
            pad=0.35,
            nodesep=0.45,
            ranksep=0.55
        ];

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#17283F",
            color="#36536D",
            fontcolor="#E2E8F0",
            fontname="Arial",
            fontsize=11,
            margin="0.18,0.15"
        ];

        edge [
            color="#64748B",
            arrowsize=0.7,
            fontcolor="#94A3B8",
            fontsize=9
        ];

        Pilot [label="Pilot\\nTransmission"];

        Channel [label="Wireless\\nChannel"];

        Estimation [label="Least Squares\\nChannel Estimation"];

        Features [label="Channel Feature\\nExtraction"];

        AI [
            label="Random Forest\\nDecision Engine",
            fillcolor="#123D4A",
            color="#22D3EE",
            penwidth=2
        ];

        Selection [
            label="Adaptive\\nModulation",
            fillcolor="#123D4A",
            color="#22D3EE"
        ];

        Data [label="Digital\\nData"];

        Transmission [label="Wireless Data\\nTransmission"];

        Equalization [label="Channel\\nEqualization"];

        Demodulation [label="Signal\\nDemodulation"];

        Evaluation [
            label="BER / Goodput\\nEvaluation",
            fillcolor="#173B35",
            color="#34D399"
        ];

        Pilot -> Channel;
        Channel -> Estimation;
        Estimation -> Features;
        Features -> AI;
        AI -> Selection;
        Data -> Selection;
        Selection -> Transmission;
        Transmission -> Equalization;
        Estimation -> Equalization;
        Equalization -> Demodulation;
        Demodulation -> Evaluation;

    }
    """, use_container_width=True)

# ==========================================================
# SECTION 04 — MACHINE LEARNING ANALYTICS
# ==========================================================

section(
    "04",
    "Machine Learning Performance",
    "Classification reliability, optimization results "
    "and model interpretability."
)

left, right = st.columns(2)

with left:

    with st.container(border=True):

        labels = ["Outage", "BPSK", "QPSK", "16QAM"]

        matrix = pd.crosstab(
            external_df["Actual_Modulation"],
            external_df["Predicted_Modulation"]
        ).reindex(
            index=labels,
            columns=labels,
            fill_value=0
        )

        fig = go.Figure(
            go.Heatmap(
                z=matrix.to_numpy(),
                x=labels,
                y=labels,
                colorscale=[
                    [0, "#101B2D"],
                    [0.4, "#155E75"],
                    [1, "#22D3EE"]
                ],
                text=matrix.to_numpy(),
                texttemplate="%{text}",
                hovertemplate=(
                    "Actual: %{y}<br>"
                    "Predicted: %{x}<br>"
                    "Samples: %{z}"
                    "<extra></extra>"
                )
            )
        )

        fig.update_layout(
            title="External Test Confusion Matrix",
            xaxis_title="Predicted modulation",
            yaxis_title="Actual modulation"
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        show_chart(
            fig,
            "confusion_matrix",
            390
        )

with right:

    with st.container(border=True):

        importance = pd.DataFrame({
            "Feature": metadata["features"],
            "Importance": model.feature_importances_
        }).sort_values("Importance")

        importance["Feature"] = importance[
            "Feature"
        ].str.replace("_", " ")

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Channel Feature Importance",
            color_discrete_sequence=["#22D3EE"]
        )

        fig.update_layout(
            xaxis_title="Relative importance",
            yaxis_title=""
        )

        show_chart(
            fig,
            "feature_importance",
            390
        )

left, right = st.columns(2)

with left:

    with st.container(border=True):

        optimization = pd.DataFrame({
            "Baseline": metadata["baseline_metrics"],
            "Optimized": metadata["optimized_metrics"]
        }).reset_index()

        optimization = optimization.rename(
            columns={"index": "Metric"}
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                name="Baseline",
                x=optimization["Metric"],
                y=optimization["Baseline"],
                marker_color="#64748B"
            )
        )

        fig.add_trace(
            go.Bar(
                name="Optimized",
                x=optimization["Metric"],
                y=optimization["Optimized"],
                marker_color="#22D3EE"
            )
        )

        fig.update_layout(
            title="Model Optimization Analysis",
            barmode="group",
            yaxis_title="Performance score"
        )

        fig.update_yaxes(range=[0, 1.05])

        show_chart(
            fig,
            "optimization",
            360
        )

with right:

    with st.container(border=True):

        fig = px.histogram(
            external_df,
            x="Prediction_Confidence",
            nbins=20,
            title="Prediction Probability Distribution",
            color_discrete_sequence=["#A78BFA"]
        )

        fig.update_layout(
            xaxis_title="Maximum class probability",
            yaxis_title="Test scenarios"
        )

        show_chart(
            fig,
            "confidence_distribution",
            360
        )

# ==========================================================
# SECTION 05 — WIRELESS CHANNEL ANALYSIS
# ==========================================================

section(
    "05",
    "Wireless Channel Intelligence",
    "Channel estimation accuracy and adaptive transmission "
    "performance across simulated propagation environments."
)

selected_channels = st.multiselect(
    "Channel environment",
    options=["AWGN", "Rayleigh", "Rician"],
    default=["AWGN", "Rayleigh", "Rician"],
    key="channel_filter"
)

channel_filtered = adaptive_df[
    adaptive_df["Channel_Type"].isin(
        selected_channels
    )
].copy()

if not channel_filtered.empty:

    active = channel_filtered[
        channel_filtered["Transmission_Active"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    ].copy()

    bits = channel_filtered["Total_Bits"].sum()

    errors = channel_filtered["Bit_Errors"].sum()

    filtered_ber = (
        errors / bits
        if bits > 0
        else None
    )

    compliance = (
        active["BER"].le(TARGET_BER).mean()
        if not active.empty
        else None
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        kpi(
            "Selected Scenarios",
            len(channel_filtered),
            "Filtered simulation environment"
        )

    with c2:

        kpi(
            "Overall BER",
            number(filtered_ber, 6),
            "Bit-weighted error rate"
        )

    with c3:

        kpi(
            "BER Compliance",
            percentage(compliance),
            "Active transmissions"
        )

    with c4:

        kpi(
            "Average Goodput",
            number(
                channel_filtered["Goodput"].mean()
            ),
            "Correct bits per channel use"
        )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            fig = px.scatter(
                channel_filtered,
                x="Actual_SNR_dB",
                y="Channel_Estimation_MSE",
                color="Channel_Type",
                log_y=True,
                title="Channel Estimation Accuracy",
                color_discrete_sequence=[
                    "#22D3EE",
                    "#A78BFA",
                    "#34D399"
                ],
                labels={
                    "Actual_SNR_dB": "Actual SNR (dB)",
                    "Channel_Estimation_MSE": "Estimation MSE"
                }
            )

            fig.update_traces(
                marker=dict(
                    size=6,
                    opacity=0.7
                )
            )

            show_chart(
                fig,
                "channel_estimation",
                390
            )

    with right:

        with st.container(border=True):

            fig = px.scatter(
                channel_filtered,
                x="Estimated_SNR_dB",
                y="Spectral_Efficiency",
                color="Selected_Modulation",
                color_discrete_map=COLORS,
                title="Adaptive Modulation Decision Map"
            )

            fig.update_yaxes(
                tickvals=[0, 1, 2, 4],
                ticktext=[
                    "Outage",
                    "BPSK",
                    "QPSK",
                    "16QAM"
                ],
                title="Selected modulation"
            )

            fig.update_xaxes(
                title="Estimated SNR (dB)"
            )

            show_chart(
                fig,
                "adaptive_decision_map",
                390
            )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            if not active.empty:

                active["Plot_BER"] = np.maximum(
                    active["BER"],
                    0.5 / active["Total_Bits"]
                )

                fig = px.scatter(
                    active,
                    x="Estimated_SNR_dB",
                    y="Plot_BER",
                    color="Channel_Type",
                    log_y=True,
                    title="Adaptive BER Performance",
                    hover_data=["BER"],
                    color_discrete_sequence=[
                        "#22D3EE",
                        "#A78BFA",
                        "#34D399"
                    ]
                )

                fig.add_hline(
                    y=TARGET_BER,
                    line_dash="dash",
                    line_color="#F87171",
                    annotation_text="Target BER"
                )

                fig.update_layout(
                    xaxis_title="Estimated SNR (dB)",
                    yaxis_title="Bit error rate"
                )

                show_chart(
                    fig,
                    "adaptive_ber",
                    390
                )

                st.caption(
                    "Zero observed errors are displayed "
                    "at a logarithmic plotting floor."
                )

            else:

                st.info(
                    "No active transmissions in "
                    "the selected scenarios."
                )

    with right:

        with st.container(border=True):

            distribution = (
                channel_filtered[
                    "Selected_Modulation"
                ].value_counts().reset_index()
            )

            distribution.columns = [
                "Modulation",
                "Scenarios"
            ]

            fig = px.pie(
                distribution,
                names="Modulation",
                values="Scenarios",
                hole=0.65,
                color="Modulation",
                color_discrete_map=COLORS,
                title="Adaptive Modulation Distribution"
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            show_chart(
                fig,
                "modulation_distribution",
                390
            )

    st.dataframe(
        channel_df[
            channel_df["Channel_Type"].isin(
                selected_channels
            )
        ].round(6),
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "Select at least one channel environment."
    )

# ==========================================================
# SECTION 06 — COMPARATIVE RESEARCH ANALYSIS
# ==========================================================

section(
    "06",
    "Communication Strategy Benchmark",
    "Comparison against fixed modulation, conventional "
    "SNR adaptation and the BER-constrained oracle."
)

improvement = comparison_metrics[
    "AI_vs_Conventional"
]

c1, c2, c3 = st.columns(3)

with c1:

    value = improvement[
        "Spectral_Efficiency_Change_Percent"
    ]

    kpi(
        "Spectral Efficiency Change",
        f"{value:+.2f}%" if value is not None else "N/A",
        "AI relative to conventional adaptation"
    )

with c2:

    value = improvement[
        "Goodput_Change_Percent"
    ]

    kpi(
        "Goodput Change",
        f"{value:+.2f}%" if value is not None else "N/A",
        "AI relative to conventional adaptation"
    )

with c3:

    value = improvement[
        "Reliable_Goodput_Change_Percent"
    ]

    kpi(
        "Reliable Goodput Change",
        f"{value:+.2f}%" if value is not None else "N/A",
        "BER-constrained comparison"
    )

left, right = st.columns(2)

with left:

    with st.container(border=True):

        show_chart(
            comparison_chart(
                "Overall_BER",
                "Bit Error Rate Comparison",
                "Overall BER",
                logarithmic=True
            ),
            "benchmark_ber",
            400
        )

with right:

    with st.container(border=True):

        show_chart(
            comparison_chart(
                "Mean_Spectral_Efficiency",
                "Spectral Efficiency Comparison",
                "Nominal bits per symbol"
            ),
            "benchmark_efficiency",
            400
        )

left, right = st.columns(2)

with left:

    with st.container(border=True):

        show_chart(
            comparison_chart(
                "Mean_Goodput",
                "Communication Goodput",
                "Correct bits per channel use"
            ),
            "benchmark_goodput",
            400
        )

with right:

    with st.container(border=True):

        show_chart(
            comparison_chart(
                "BER_Constrained_Goodput",
                "Reliable Goodput Comparison",
                "BER-constrained correct bits/channel use"
            ),
            "benchmark_reliable_goodput",
            400
        )

left, right = st.columns(2)

with left:

    with st.container(border=True):

        show_chart(
            comparison_chart(
                "BER_Compliance_Rate",
                "BER Compliance Comparison",
                "Compliance (%)",
                percent=True
            ),
            "benchmark_compliance",
            400
        )

with right:

    with st.container(border=True):

        show_chart(
            comparison_chart(
                "Outage_Rate",
                "Communication Outage Rate",
                "Outage (%)",
                percent=True
            ),
            "benchmark_outage",
            400
        )

with st.container(border=True):

    snr_plot = snr_df.copy()

    snr_plot["SNR_Center"] = (
        snr_plot["SNR_Bin"] + 2.5
    )

    snr_plot = snr_plot.sort_values(
        ["Method", "SNR_Center"]
    )

    fig = px.line(
        snr_plot,
        x="SNR_Center",
        y="BER_Constrained_Goodput",
        color="Method",
        markers=True,
        color_discrete_map=METHOD_COLORS,
        title="Reliable Goodput Across SNR Conditions"
    )

    fig.update_traces(
        line=dict(width=2.5)
    )

    fig.update_layout(
        xaxis_title="Estimated SNR (dB)",
        yaxis_title="Reliable correct bits/channel use"
    )

    show_chart(
        fig,
        "snr_goodput",
        450
    )

st.caption(
    "The oracle uses simulated BER outcomes and is "
    "not a deployable prediction method. "
    "Zero BER values are plotted at a floor of 10⁻⁸."
)

with st.expander(
    "Complete Numerical Benchmark Results"
):

    st.dataframe(
        comparison_df.round(6),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Benchmark Dataset",
        comparison_df.to_csv(index=False),
        file_name="communication_benchmark.csv",
        mime="text/csv"
    )

# ==========================================================
# SECTION 07 — DEEPMIMO VALIDATION
# ==========================================================

section(
    "07",
    "DeepMIMO External Validation",
    "Held-out ray-tracing-derived channel evaluation "
    "and modulation reliability analysis."
)

c1, c2, c3, c4 = st.columns(4)

with c1:

    kpi(
        "Test Scenarios",
        external_metrics["test_samples"],
        "Held-out DeepMIMO samples"
    )

with c2:

    kpi(
        "Active Transmissions",
        external_metrics["total_transmissions"],
        "AI-selected transmissions"
    )

with c3:

    kpi(
        "BER-Compliant",
        external_metrics["ber_compliant_transmissions"],
        "BER at or below 0.01"
    )

with c4:

    kpi(
        "BER Violations",
        external_metrics["ber_target_violations"],
        "BER above the target"
    )

left, right = st.columns(2)

with left:

    with st.container(border=True):

        labels = [
            "Outage",
            "BPSK",
            "QPSK",
            "16QAM"
        ]

        actual = external_df[
            "Actual_Modulation"
        ].value_counts().reindex(
            labels,
            fill_value=0
        )

        predicted = external_df[
            "Predicted_Modulation"
        ].value_counts().reindex(
            labels,
            fill_value=0
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                name="Actual",
                x=labels,
                y=actual.to_numpy(),
                marker_color="#64748B"
            )
        )

        fig.add_trace(
            go.Bar(
                name="AI Prediction",
                x=labels,
                y=predicted.to_numpy(),
                marker_color="#22D3EE"
            )
        )

        fig.update_layout(
            title="Actual vs Predicted Modulation",
            barmode="group",
            yaxis_title="Test scenarios"
        )

        show_chart(
            fig,
            "deepmimo_predictions",
            370
        )

with right:

    with st.container(border=True):

        reliability = pd.DataFrame({
            "Status": [
                "BER Compliant",
                "BER Violation",
                "Outage"
            ],
            "Scenarios": [
                external_metrics[
                    "ber_compliant_transmissions"
                ],
                external_metrics[
                    "ber_target_violations"
                ],
                external_metrics[
                    "total_outages"
                ]
            ]
        })

        fig = px.pie(
            reliability,
            names="Status",
            values="Scenarios",
            hole=0.68,
            title="Transmission Reliability",
            color="Status",
            color_discrete_map={
                "BER Compliant": "#34D399",
                "BER Violation": "#F87171",
                "Outage": "#64748B"
            }
        )

        fig.update_traces(
            textinfo="percent+label",
            textposition="inside"
        )

        show_chart(
            fig,
            "deepmimo_reliability",
            370
        )

with st.expander(
    "Explore Individual DeepMIMO Predictions"
):

    modulation_filter = st.selectbox(
        "Predicted modulation",
        ["All", "Outage", "BPSK", "QPSK", "16QAM"]
    )

    if modulation_filter == "All":

        filtered = external_df.copy()

    else:

        filtered = external_df[
            external_df["Predicted_Modulation"]
            == modulation_filter
        ].copy()

    columns = [
        "Estimated_SNR_dB",
        "Actual_Modulation",
        "Predicted_Modulation",
        "Prediction_Confidence",
        "Selected_Modulation_BER",
        "Estimated_Goodput",
        "BER_Target_Violation"
    ]

    st.dataframe(
        filtered[columns].round(6),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download External Test Predictions",
        filtered.to_csv(index=False),
        file_name="deepmimo_predictions.csv",
        mime="text/csv"
    )

# ==========================================================
# SECTION 08 — RESEARCH CONFIGURATION
# ==========================================================

section(
    "08",
    "Research Configuration",
    "Model parameters, experimental methodology "
    "and system specifications."
)

left, right = st.columns(2)

with left:

    with st.container(border=True):

        st.markdown("### Communication Specifications")

        specification = pd.DataFrame({
            "Parameter": [
                "Machine Learning Model",
                "Training Dataset",
                "Channel Estimation",
                "Modulation Techniques",
                "Channel Models",
                "Target BER",
                "Pilot Symbols",
                "Data Symbols",
                "Equalization",
                "Implementation"
            ],
            "Configuration": [
                metadata["selected_model"],
                "Rayleigh + DeepMIMO",
                "Pilot-based Least Squares",
                "BPSK / QPSK / 16-QAM",
                "AWGN / Rayleigh / Rician",
                "0.01",
                "4",
                "32",
                "Estimated-CSI Zero Forcing",
                "Software Simulation"
            ]
        })

        st.dataframe(
            specification,
            use_container_width=True,
            hide_index=True
        )

with right:

    with st.container(border=True):

        st.markdown("### Conventional Adaptation Thresholds")

        thresholds = comparison_metrics[
            "SNR_Thresholds_dB"
        ]

        threshold_df = pd.DataFrame({
            "Modulation": list(thresholds.keys()),
            "Minimum SNR (dB)": list(
                thresholds.values()
            )
        })

        st.dataframe(
            threshold_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Selected Model Parameters")

        st.json(
            metadata["selected_model_parameters"],
            expanded=False
        )

# ==========================================================
# SECTION 09 — RESEARCH REPORTS
# ==========================================================

section(
    "09",
    "Research Documentation",
    "Download experimental results, evaluation reports "
    "and supporting research outputs."
)

reports = {
    "Dataset Validation":
        "hybrid_dataset_validation.txt",

    "AI Training":
        "ai_training_report.txt",

    "Model Optimization":
        "model_optimization_report.txt",

    "External Testing":
        "external_test_report.txt",

    "System Integration":
        "adaptive_system_report.txt",

    "Final Performance":
        "final_performance_report.txt"
}

report_columns = st.columns(3)

for index, (label, filename) in enumerate(
    reports.items()
):

    path = RESULTS_DIR / filename

    with report_columns[index % 3]:

        with st.container(border=True):

            st.markdown(f"**{label}**")

            st.caption("Research evaluation report")

            if path.exists():

                st.download_button(
                    label="Download Report",
                    data=path.read_bytes(),
                    file_name=filename,
                    mime="text/plain",
                    key=f"download_{filename}",
                    use_container_width=True
                )

            else:

                st.caption("Report unavailable")

with st.expander(
    "Research Limitations and Future Scope"
):

    st.markdown("### Experimental Limitations")

    limitations = list(
        dict.fromkeys(
            external_metrics.get(
                "limitations", []
            )
            + system_metrics.get(
                "Limitations", []
            )
            + comparison_metrics.get(
                "Limitations", []
            )
        )
    )

    for limitation in limitations:

        st.markdown(f"- {limitation}")

    st.markdown("### Future Research Directions")

    st.markdown("""
    - Deep learning-based channel estimation.
    - Reinforcement learning-based modulation selection.
    - Massive MIMO and OFDM integration.
    - Independent DeepMIMO propagation environments.
    - Real-time software-defined radio implementation.
    - Channel coding and packet-level evaluation.
    - Hardware-based wireless communication validation.
    """)

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown("""
<div class="footer">

    <strong style="color:#22D3EE">
        ADAPT / INTELLIGENT COMMUNICATION
    </strong>

    <br><br>

    AI-Driven Adaptive Digital Communication System
    with Intelligent Channel Estimation
    and Modulation Optimization

    <br><br>

    Developed by Carolyn Paul

    <br>

    Department of Electronics and Communication Engineering

    <br>

    CHRIST (Deemed to be University), Bengaluru

    <br><br>

    Research and Simulation Platform

</div>
""", unsafe_allow_html=True)