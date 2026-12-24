from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

DATASETS = {
    "Scheduling simulation": "simulation_results.csv",
    "Forecast-informed scheduling": "forecast_scheduling_results.csv",
    "Forecast accuracy": "forecast_metrics.csv",
    "Q-learning scheduler": "rl_results.csv",
    "Repeated-seed simulation": "simulation_repeated_seeds.csv",
}

POLICY_LABELS = {
    "baseline": "Run immediately",
    "threshold": "Threshold rule",
    "forecast_seasonal24": "Previous-day forecast",
    "forecast_seasonal168": "Previous-week forecast",
    "forecast_persistence": "Persistence forecast",
    "forecast_oracle": "Perfect-foresight upper bound",
    "forecast_validation_tuned_blend": "Validation-tuned blend",
    "rl_q_learning": "Q-learning",
    "persistence": "Persistence",
    "seasonal_naive_24h": "Seasonal naive (24h)",
    "seasonal_naive_168h": "Seasonal naive (168h)",
    "moving_average_24h": "Moving average (24h)",
    "validation_tuned_blend": "Validation-tuned blend",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "paper_ensemble": "Paper-style LSTM + XGBoost",
}

POLICY_COLORS = {
    "Run immediately": "#64748B",
    "Threshold rule": "#A78BFA",
    "Previous-day forecast": "#60A5FA",
    "Previous-week forecast": "#818CF8",
    "Persistence forecast": "#94A3B8",
    "Validation-tuned blend": "#2DD4BF",
    "Q-learning": "#FBBF24",
    "Perfect-foresight upper bound": "#F472B6",
}

st.set_page_config(
    page_title="Carbon-Aware Scheduling",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(45, 212, 191, 0.08), transparent 34%),
            #0B1220;
    }
    .main .block-container {
        max-width: 1480px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #131C2E;
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }
    [data-testid="stMetric"] {
        background: #131C2E;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] p {
        color: #A8B5C9;
        font-size: 0.82rem;
    }
    [data-testid="stMetricValue"] {
        color: #E6EDF7;
    }
    .eyebrow {
        color: #2DD4BF;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .hero-copy {
        color: #A8B5C9;
        max-width: 850px;
        margin-top: -0.5rem;
        margin-bottom: 1.4rem;
    }
    .section-note {
        color: #A8B5C9;
        font-size: 0.9rem;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #2DD4BF;
        border-bottom-color: #2DD4BF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_result(filename):
    path = RESULTS / filename
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        st.error(f"Could not read `{path.relative_to(ROOT)}`: {exc}")
        return None


def policy_label(policy):
    return POLICY_LABELS.get(policy, str(policy).replace("_", " ").title())


def style_figure(fig, height=390):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        font={"color": "#E6EDF7", "family": "sans-serif"},
        height=height,
        margin={"l": 12, "r": 12, "t": 28, "b": 12},
        legend={"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "y": 1.12},
        hoverlabel={"bgcolor": "#131C2E", "font_color": "#E6EDF7"},
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(148,163,184,0.22)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)")
    return fig


results = {label: load_result(filename) for label, filename in DATASETS.items()}
available_regions = sorted(
    {
        region
        for frame in results.values()
        if frame is not None and "region" in frame
        for region in frame["region"].dropna().astype(str).unique()
    }
)

if not available_regions:
    st.error("No result CSVs with a `region` column were found in the results folder.")
    st.info("Run the project simulations and forecast evaluation, then refresh this page.")
    st.stop()

simulation = results["Scheduling simulation"]
forecast_scheduling = results["Forecast-informed scheduling"]
forecast_metrics = results["Forecast accuracy"]
rl_results = results["Q-learning scheduler"]

st.sidebar.markdown("## Carbon-aware workloads")
st.sidebar.caption("India and UK grid results · local project data")
region = st.sidebar.selectbox(
    "Grid region",
    available_regions,
    index=available_regions.index("India") if "India" in available_regions else 0,
)

flex_options = (
    sorted(simulation["flexible_fraction"].dropna().unique().tolist())
    if simulation is not None and "flexible_fraction" in simulation
    else [0.6]
)
flex_default = min(range(len(flex_options)), key=lambda i: abs(flex_options[i] - 0.6))
flexible_fraction = st.sidebar.selectbox(
    "Flexible workloads",
    flex_options,
    index=flex_default,
    format_func=lambda value: f"{value:.0%}",
)

slack_options = set()
for frame in (simulation, forecast_scheduling):
    if frame is not None and "slack_hours" in frame:
        slack_options.update(frame["slack_hours"].dropna().astype(int).tolist())
slack_options = sorted(slack_options) or [24]
slack_default = min(range(len(slack_options)), key=lambda i: abs(slack_options[i] - 24))
slack_hours = st.sidebar.selectbox(
    "Maximum scheduling delay",
    slack_options,
    index=slack_default,
    format_func=lambda value: f"{value} hours",
)
st.sidebar.divider()
st.sidebar.caption("Dashboard reads the generated CSV results; it does not retrain models.")


def scenario_results(selected_region, flexible, slack):
    parts = []
    preferred_forecast_results = pd.DataFrame()
    if forecast_scheduling is not None and np.isclose(flexible, 0.6):
        preferred_forecast_results = forecast_scheduling[
            (forecast_scheduling["region"] == selected_region)
            & (forecast_scheduling["slack_hours"] == slack)
        ].copy()

    if not preferred_forecast_results.empty:
        parts.append(preferred_forecast_results)
    elif simulation is not None:
        base = simulation[
            (simulation["region"] == selected_region)
            & np.isclose(simulation["flexible_fraction"], flexible)
            & (simulation["slack_hours"] == slack)
        ].copy()
        if not base.empty:
            parts.append(base)

    if (
        rl_results is not None
        and np.isclose(flexible, 0.6)
        and slack == 24
    ):
        learned = rl_results[
            (rl_results["region"] == selected_region)
            & (rl_results["policy"] == "rl_q_learning")
        ].copy()
        if not learned.empty:
            learned["flexible_fraction"] = flexible
            learned["slack_hours"] = slack
            parts.append(learned)

    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True, sort=False)
    combined["policy_label"] = combined["policy"].map(policy_label)
    return combined.drop_duplicates(subset=["region", "policy"], keep="last")


def format_policy_chart(frame, x="policy_label", y="savings_pct", height=370):
    fig = px.bar(
        frame,
        x=x,
        y=y,
        color="policy_label",
        color_discrete_map=POLICY_COLORS,
        labels={
            "policy_label": "Scheduling policy",
            "savings_pct": "Emission savings (%)",
            "slack_hours": "Maximum delay (hours)",
            "MAE": "MAE (gCO₂/kWh)",
        },
        text_auto=".1f",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    return style_figure(fig, height)


scenario = scenario_results(region, flexible_fraction, slack_hours)
baseline_rows = scenario[scenario["policy"] == "baseline"] if not scenario.empty else pd.DataFrame()
actionable = (
    scenario[~scenario["policy"].isin(["baseline", "forecast_oracle"])]
    if not scenario.empty
    else pd.DataFrame()
)
best_policy = (
    actionable.sort_values("savings_pct", ascending=False).iloc[0]
    if not actionable.empty
    else None
)

st.markdown('<div class="eyebrow">Carbon-aware workload scheduling</div>', unsafe_allow_html=True)
st.title("Grid intelligence dashboard")
st.markdown(
    '<div class="hero-copy">Explore forecast accuracy, carbon savings and scheduling trade-offs '
    "across the India and UK electricity grids. Results use the project's generated evaluation "
    "outputs.</div>",
    unsafe_allow_html=True,
)

tab_overview, tab_scheduling, tab_forecasts, tab_rl, tab_data = st.tabs(
    ["Overview", "Scheduling", "Forecast accuracy", "Q-learning", "Data"]
)

with tab_overview:
    st.subheader(f"{region} grid at a glance")
    st.caption(
        f"Scenario: {flexible_fraction:.0%} flexible workloads · "
        f"{slack_hours}-hour maximum delay"
    )
    baseline_emissions = (
        float(baseline_rows.iloc[0]["emissions_kg"])
        if not baseline_rows.empty and "emissions_kg" in baseline_rows
        else None
    )
    avoided_tonnes = None
    if best_policy is not None and baseline_emissions is not None:
        policy_emissions = best_policy.get("emissions_kg")
        if pd.notna(policy_emissions):
            avoided_tonnes = (baseline_emissions - float(policy_emissions)) / 1000
        else:
            avoided_tonnes = baseline_emissions * float(best_policy["savings_pct"]) / 100 / 1000

    blend_mae = None
    if forecast_metrics is not None:
        selected = forecast_metrics[
            (forecast_metrics["region"] == region)
            & (forecast_metrics["horizon_h"] == 1)
            & (forecast_metrics["model"] == "validation_tuned_blend")
        ]
        if not selected.empty:
            blend_mae = float(selected.iloc[0]["MAE"])

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Baseline emissions",
        f"{baseline_emissions / 1000:,.1f} tCO₂" if baseline_emissions is not None else "—",
    )
    kpi2.metric(
        "Best operational saving",
        f"{best_policy['savings_pct']:.2f}%" if best_policy is not None else "—",
        best_policy["policy_label"] if best_policy is not None else "No matching result",
    )
    kpi3.metric(
        "Avoided emissions",
        f"{avoided_tonnes:,.2f} tCO₂" if avoided_tonnes is not None else "—",
    )
    kpi4.metric("1-hour blend MAE", f"{blend_mae:.2f} gCO₂/kWh" if blend_mae is not None else "—")

    left, right = st.columns([1.45, 1])
    with left:
        st.markdown("#### Policy comparison")
        if scenario.empty:
            st.info("No scheduling result matches this region and scenario.")
        else:
            chart_data = scenario[scenario["policy"] != "forecast_persistence"]
            fig = format_policy_chart(chart_data)
            fig.update_layout(yaxis_title="Emission savings vs baseline (%)", xaxis_title="")
            st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("#### What to notice")
        if best_policy is not None:
            st.markdown(
                f"**{best_policy['policy_label']}** currently leads the available "
                f"non-oracle policies for this selection, saving "
                f"**{best_policy['savings_pct']:.2f}%** against run-immediately scheduling."
            )
        st.markdown(
            '<div class="section-note">The oracle policy uses perfect future knowledge and is '
            "shown only as an upper-bound reference, not a deployable forecast.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        if best_policy is not None:
            st.metric("Mean job delay", f"{float(best_policy['mean_delay_h']):.2f} h")
            st.metric("Deadline violations", int(best_policy["violations"]))

    st.markdown("#### Flexibility sensitivity")
    if np.isclose(flexible_fraction, 0.6) and forecast_scheduling is not None:
        sensitivity = forecast_scheduling[
            forecast_scheduling["region"] == region
        ].copy()
        if rl_results is not None:
            learned = rl_results[
                (rl_results["region"] == region)
                & (rl_results["policy"] == "rl_q_learning")
            ].copy()
            if not learned.empty:
                learned["flexible_fraction"] = 0.6
                learned["slack_hours"] = 24
                sensitivity = pd.concat([sensitivity, learned], ignore_index=True, sort=False)
    elif simulation is not None:
        sensitivity = simulation[
            (simulation["region"] == region)
            & np.isclose(simulation["flexible_fraction"], flexible_fraction)
            & (simulation["policy"].isin(["threshold", "forecast_seasonal24", "forecast_oracle"]))
        ].copy()
    else:
        sensitivity = pd.DataFrame()
    if not sensitivity.empty:
        sensitivity = sensitivity[
            sensitivity["policy"].isin([
                "threshold",
                "forecast_seasonal24",
                "forecast_validation_tuned_blend",
                "forecast_oracle",
                "rl_q_learning",
            ])
        ].copy()
        sensitivity["policy_label"] = sensitivity["policy"].map(policy_label)
        fig = px.line(
            sensitivity,
            x="slack_hours",
            y="savings_pct",
            color="policy_label",
            markers=True,
            color_discrete_map=POLICY_COLORS,
            labels={
                "slack_hours": "Maximum delay (hours)",
                "savings_pct": "Emission savings (%)",
                "policy_label": "Policy",
            },
        )
        st.plotly_chart(style_figure(fig, 340), width="stretch")
    else:
        st.info("Sensitivity results are not available for this selection.")

with tab_scheduling:
    st.subheader("Scheduling outcomes")
    st.markdown(
        '<div class="section-note">Compare emission savings with the cost of waiting. '
        "The perfect-foresight oracle is an unattainable reference.</div>",
        unsafe_allow_html=True,
    )
    if scenario.empty:
        st.info("No scheduling result matches this region and scenario.")
    else:
        left, right = st.columns([1.3, 1])
        with left:
            fig = format_policy_chart(scenario)
            fig.update_layout(yaxis_title="Emission savings (%)", xaxis_title="")
            st.plotly_chart(fig, width="stretch")
        with right:
            metrics_view = scenario[
                ["policy_label", "savings_pct", "mean_delay_h", "violations", "n_jobs"]
            ].rename(
                columns={
                    "policy_label": "Policy",
                    "savings_pct": "Savings (%)",
                    "mean_delay_h": "Mean delay (h)",
                    "violations": "Violations",
                    "n_jobs": "Jobs",
                }
            )
            st.dataframe(
                metrics_view.style.format(
                    {"Savings (%)": "{:.2f}", "Mean delay (h)": "{:.2f}", "Violations": "{:.0f}", "Jobs": "{:.0f}"}
                ),
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "Savings are relative to the run-immediately baseline for the same workload trace."
        )

with tab_forecasts:
    st.subheader(f"Forecast accuracy · {region}")
    if forecast_metrics is None:
        st.info("Forecast metrics are not available.")
    else:
        forecast_region = forecast_metrics[forecast_metrics["region"] == region].copy()
        metric_options = {"MAE": "MAE (gCO₂/kWh)", "RMSE": "RMSE (gCO₂/kWh)", "MAPE_%": "MAPE (%)"}
        metric_key = st.selectbox("Error metric", list(metric_options), key="forecast_metric")
        horizons = sorted(forecast_region["horizon_h"].dropna().astype(int).unique().tolist())
        chosen_horizons = st.multiselect(
            "Forecast horizons",
            horizons,
            default=horizons,
            format_func=lambda value: f"{value}h",
        )
        filtered = forecast_region[
            forecast_region["horizon_h"].isin(chosen_horizons)
        ].copy()
        if filtered.empty:
            st.info("Choose at least one horizon to display forecast results.")
        else:
            filtered["model_label"] = filtered["model"].map(policy_label)
            fig = px.bar(
                filtered,
                x="horizon_h",
                y=metric_key,
                color="model_label",
                barmode="group",
                labels={
                    "horizon_h": "Forecast horizon",
                    metric_key: metric_options[metric_key],
                    "model_label": "Forecast model",
                },
                text_auto=".2f",
            )
            st.plotly_chart(style_figure(fig, 440), width="stretch")
            blend_rows = forecast_region[
                forecast_region["model"].isin(["validation_tuned_blend", "paper_ensemble"])
            ][["horizon_h", "model", "MAE", "RMSE", "MAPE_%"]].copy()
            blend_rows["model"] = blend_rows["model"].map(policy_label)
            st.markdown("#### Validation-tuned blend vs paper-style ensemble")
            st.dataframe(
                blend_rows.rename(
                    columns={
                        "horizon_h": "Horizon (h)",
                        "model": "Model",
                        "MAE": "MAE (gCO₂/kWh)",
                        "RMSE": "RMSE (gCO₂/kWh)",
                        "MAPE_%": "MAPE (%)",
                    }
                ).sort_values(["Horizon (h)", "Model"]),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "The 2023 holdout is used for evaluation, not for selecting the validation-tuned blend."
            )

with tab_rl:
    st.subheader("Q-learning policy benchmark")
    st.markdown(
        '<div class="section-note">Tabular Q-learning trained on historical data and evaluated '
        "alongside rule-based and forecast-based policies. The reported RL run uses 60% flexible "
        "jobs and 24 hours of slack.</div>",
        unsafe_allow_html=True,
    )
    if rl_results is None:
        st.info("Q-learning results are not available. Run `python -m src.scheduling.rl_scheduler`.")
    else:
        learned_results = rl_results[rl_results["policy"] == "rl_q_learning"].copy()
        cards = st.columns(len(learned_results))
        for card, (_, row) in zip(cards, learned_results.iterrows()):
            with card:
                card.metric(f"{row['region']} savings", f"{row['savings_pct']:.2f}%")
                st.caption(
                    f"Mean delay {row['mean_delay_h']:.2f} h · "
                    f"{int(row['violations'])} deadline violations"
                )
        rl_chart_data = rl_results.copy()
        rl_chart_data["policy_label"] = rl_chart_data["policy"].map(policy_label)
        fig = px.bar(
            rl_chart_data,
            x="region",
            y="savings_pct",
            color="policy_label",
            barmode="group",
            color_discrete_map=POLICY_COLORS,
            labels={
                "region": "Grid region",
                "savings_pct": "Emission savings (%)",
                "policy_label": "Policy",
            },
            text_auto=".1f",
        )
        st.plotly_chart(style_figure(fig, 420), width="stretch")
        st.dataframe(
            rl_results.rename(
                columns={
                    "region": "Region",
                    "policy": "Policy",
                    "savings_pct": "Savings (%)",
                    "emissions_kg": "Emissions (kg CO₂)",
                    "mean_delay_h": "Mean delay (h)",
                    "violations": "Violations",
                    "n_jobs": "Jobs",
                }
            ),
            hide_index=True,
            width="stretch",
        )

with tab_data:
    st.subheader("Results explorer")
    dataset_name = st.selectbox("Choose a results dataset", list(DATASETS))
    data = results[dataset_name]
    if data is None:
        st.info(f"`results/{DATASETS[dataset_name]}` has not been generated yet.")
    else:
        st.caption(f"{len(data):,} rows · {len(data.columns)} columns")
        st.dataframe(data, hide_index=True, width="stretch")
        st.download_button(
            "Download CSV",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name=DATASETS[dataset_name],
            mime="text/csv",
        )

st.divider()
st.caption(
    "Carbon-Aware Workload Scheduling · India and UK · Emissions are reported in kg CO₂; "
    "carbon-intensity forecast errors are in gCO₂/kWh."
)
