"""EV Charging Demand Prediction and Usage Pattern Analysis - Streamlit dashboard.

Run from the project root:

    python main.py                     # once: builds data, models and results
    streamlit run streamlit/app.py
"""

import sys
from datetime import date, time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))  # project root, for src/

import analytics  # noqa: E402
import data_loader as loader  # noqa: E402
import utils as u  # noqa: E402
from src.models import forecasting as fc  # noqa: E402

st.set_page_config(
    page_title="EV Charging Demand Dashboard",
    page_icon=":material/ev_station:",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Chart styling (validated categorical palette, fixed slot order)
# ---------------------------------------------------------------------------

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRIMARY = SERIES[0]
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INCREASE = "#ec4647"  # SHAP: pushes prediction up
DECREASE = "#257de0"  # SHAP: pushes prediction down
CLASS_COLORS = {"Normal Demand": SERIES[0], "High Demand": SERIES[1]}
GRID = "#e7e7e7"

FLOW_STEPS = [
    "Data Understanding",
    "Data Cleaning",
    "EDA",
    "Feature Engineering",
    "Regression",
    "Classification",
    "Forecasting",
    "Model Explainability",
    "Streamlit Dashboard",
]


def style_figure(figure, height=380, legend=True):
    figure.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        hoverlabel=dict(bgcolor="white"),
        bargap=0.25,
    )
    figure.update_xaxes(showgrid=False, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def show_chart(figure, height=380, legend=True):
    st.plotly_chart(style_figure(figure, height, legend), width="stretch")


def horizontal_bar(data, value, label, title, value_format=",.0f", color=PRIMARY, error=None):
    data = data.sort_values(value)
    figure = go.Figure(
        go.Bar(
            x=data[value],
            y=data[label],
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            error_x=dict(type="data", array=data[error], color="#999999", thickness=1) if error else None,
            hovertemplate=f"%{{y}}<br>{title}: %{{x:{value_format}}}<extra></extra>",
            texttemplate=f"%{{x:{value_format}}}",
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(title=title, xaxis_title=None, yaxis_title=None)
    figure.update_xaxes(showticklabels=False, showgrid=False)
    figure.update_yaxes(showgrid=False)
    return figure


def fmt_number(value, decimals=0):
    return f"{value:,.{decimals}f}"


# ---------------------------------------------------------------------------
# Startup checks and data
# ---------------------------------------------------------------------------

missing = loader.missing_artifacts()
if missing:
    st.title("EV Charging Demand Dashboard")
    st.error("The dashboard's models and results have not been built yet.")
    st.markdown(
        "Place the raw data at `data/raw/ChargingRecords.csv`, run this once from the project root "
        "(about 10–15 minutes), then refresh the page:"
    )
    st.code("python main.py", language="bash")
    st.caption("`python streamlit/train_models.py` does the same but skips steps whose outputs already exist.")
    st.markdown("Missing files:")
    for path in missing:
        st.markdown(f"- `{path.relative_to(u.PROJECT_ROOT)}`")
    st.stop()

sessions = loader.load_sessions()
metadata = loader.load_metadata()
threshold = metadata["demand_threshold"]


@st.cache_data
def charger_catalogue(data):
    catalogue = (
        data.sort_values("StartDatetime")
        .groupby("ChargerID")
        .agg(
            Location=("Location", "last"),
            Charger_Type_Label=("Charger_Type_Label", "last"),
            Company_Label=("Company_Label", "last"),
            Sessions=("Demand", "size"),
        )
        .reset_index()
    )
    catalogue["Display"] = (
        "Charger "
        + catalogue["ChargerID"].astype(str)
        + " · "
        + catalogue["Location"]
        + " · "
        + catalogue["Charger_Type_Label"]
        + " · "
        + catalogue["Company_Label"]
        + " ("
        + catalogue["Sessions"].map("{:,}".format)
        + " sessions)"
    )
    return catalogue.sort_values("Sessions", ascending=False)


@st.cache_data
def user_catalogue(data):
    users = data[data["UserID"] != u.UNKNOWN_USER_ID].groupby("UserID").size().sort_values(ascending=False)
    return users


# ---------------------------------------------------------------------------
# Sidebar: navigation and filters
# ---------------------------------------------------------------------------

PAGES = {
    "Overview": ":material/dashboard:",
    "Location & Charger": ":material/ev_station:",
    "Time Trends": ":material/schedule:",
    "Demand Prediction": ":material/bolt:",
    "High-Demand Prediction": ":material/trending_up:",
    "Demand Forecast": ":material/query_stats:",
    "Model Performance": ":material/leaderboard:",
    "Feature Importance": ":material/bar_chart:",
    "Explanations (SHAP & LIME)": ":material/psychology:",
}

with st.sidebar:
    st.title("EV Charging Demand")
    page = st.radio(
        "Page",
        list(PAGES.keys()),
        format_func=lambda name: f"{PAGES[name]} {name}",
        label_visibility="collapsed",
    )

    st.divider()
    st.subheader("Filters")
    st.caption("Apply to the analysis pages, the test-set results and the forecast.")

    min_date = sessions["Start_Date"].min().date()
    max_date = sessions["Start_Date"].max().date()

    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if not isinstance(date_range, (list, tuple)) or len(date_range) != 2:
        date_range = (min_date, max_date)

    filters = {
        "date_range": date_range,
        "locations": st.multiselect("Location", sorted(sessions["Location"].unique()), placeholder="All locations"),
        "charger_types": st.multiselect(
            "Charger type", sorted(sessions["Charger_Type_Label"].unique()), placeholder="All types"
        ),
        "companies": st.multiselect(
            "Charger company", sorted(sessions["Company_Label"].unique()), placeholder="All companies"
        ),
        "time_periods": st.multiselect("Time of day", u.TIME_PERIOD_ORDER, placeholder="All periods"),
        "day_type": st.radio("Day type", ["All days", "Weekdays", "Weekends"], horizontal=True),
    }

    st.divider()
    st.caption(f"Data: {min_date:%d %b %Y} – {max_date:%d %b %Y}  \n" f"Models built: {metadata['built_at']}")

filtered = analytics.apply_filters(sessions, filters)
filtered_test = filtered[filtered["Split"] == "Test"]

if filtered.empty and page in ("Overview", "Location & Charger", "Time Trends"):
    st.warning("No sessions match the current filters. Widen the filters in the sidebar.")
    st.stop()


# ---------------------------------------------------------------------------
# Shared session-input form for the prediction pages
# ---------------------------------------------------------------------------


def session_input_form(prefix):
    chargers = charger_catalogue(sessions)
    users = user_catalogue(sessions)

    with st.container(border=True):
        col1, col2 = st.columns(2)

        with col1:
            location_options = ["All locations"] + sorted(chargers["Location"].unique())
            location = st.selectbox("Location", location_options, key=f"{prefix}_location")
            charger_choices = chargers if location == "All locations" else chargers[chargers["Location"] == location]
            charger_display = st.selectbox(
                "Charger",
                charger_choices["Display"].tolist(),
                key=f"{prefix}_charger",
                help="Location, charger type and company come from the selected charger.",
            )
            charger_id = int(charger_choices.loc[charger_choices["Display"] == charger_display, "ChargerID"].iloc[0])

        with col2:
            user_mode = st.radio(
                "User",
                ["Registered user", "Unknown user (ID 0)"],
                horizontal=True,
                key=f"{prefix}_user_mode",
            )
            if user_mode == "Registered user":
                user_id = st.selectbox(
                    "User ID",
                    users.index.tolist(),
                    format_func=lambda uid: f"User {uid} ({users[uid]:,} sessions)",
                    key=f"{prefix}_user",
                )
            else:
                user_id = u.UNKNOWN_USER_ID
                st.caption("Unknown users have no personal history; the model relies on the charger and time.")

        col3, col4 = st.columns(2)
        session_date = col3.date_input("Session date", value=date(2022, 10, 1), key=f"{prefix}_date")
        session_time = col4.time_input("Start time", value=time(18, 0), step=900, key=f"{prefix}_time")

        submitted = st.button("Predict", type="primary", key=f"{prefix}_submit")

    return submitted, charger_id, int(user_id), pd.Timestamp.combine(session_date, session_time)


def contribution_chart(table, title, unit_label):
    table = table.iloc[::-1]
    colors = np.where(table["SHAP"] >= 0, INCREASE, DECREASE)
    figure = go.Figure(
        go.Bar(
            x=table["SHAP"],
            y=table["Label"],
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            hovertemplate="%{y}<br>Contribution: %{x:+.3f} " + unit_label + "<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_color="#c2c2c2", line_width=1)
    figure.update_layout(title=title, xaxis_title=f"SHAP contribution ({unit_label})", yaxis_title=None)
    return figure


def lime_chart(rules, title, unit_label):
    table = rules.iloc[::-1]
    colors = np.where(table["Weight"] >= 0, INCREASE, DECREASE)
    figure = go.Figure(
        go.Bar(
            x=table["Weight"],
            y=table["Rule"],
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            hovertemplate="%{y}<br>Weight: %{x:+.3f} " + unit_label + "<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_color="#c2c2c2", line_width=1)
    figure.update_layout(title=title, xaxis_title=f"LIME weight ({unit_label})", yaxis_title=None)
    return figure


def show_lime_explanation(task, raw_features, key):
    unit = "kWh" if task == "regression" else "probability"
    explainer = loader.load_lime_explainer(task)
    with st.spinner("Running LIME ..."):
        result = explainer.explain(raw_features[u.MODEL_FEATURES], num_features=10)

    show_chart(
        lime_chart(result["rules"], f"LIME rules (local fit R² {result['score']:.2f})", unit),
        height=420,
        legend=False,
    )
    st.caption(
        f"LIME perturbs this session, fits a simple weighted linear model around it and reports rules in real units. "
        f"Model output {result['prediction']:.3f}, LIME's local estimate {result['local_prediction']:.3f}. "
        "Missing history (new or unknown users) is filled with training medians, so rules may mention those values."
    )


def explanation_panel(task, result):
    method = (
        st.segmented_control("Explanation method", ["SHAP", "LIME"], default="SHAP", key=f"{task}_explanation_method")
        or "SHAP"
    )

    if method == "LIME":
        show_lime_explanation(task, result["raw"], key=task)
        return

    explainer = loader.load_explainers()[task]
    values, base = analytics.explain_session(explainer, result["processed"], task)
    if values is None:
        st.info("SHAP is not available for this model type.")
        return

    table = analytics.top_shap_contributions(values, loader.processed_feature_names(), result["processed"][0])
    if task == "regression":
        title, unit = f"SHAP: why this prediction? (baseline {base:.2f} kWh)", "kWh"
        note = "Red bars push the prediction up, blue bars push it down. Baseline = average model prediction."
    else:
        title, unit = f"SHAP: why this prediction? (baseline probability {base:.2f})", "probability"
        note = "Red bars raise the high-demand probability, blue bars lower it."
    show_chart(contribution_chart(table, title, unit), height=420, legend=False)
    st.caption(note)


def run_prediction(prefix):
    submitted, charger_id, user_id, start = session_input_form(prefix)

    state_key = f"{prefix}_result"
    if submitted:
        models = loader.load_models()
        try:
            raw, processed = analytics.prepare_session(
                sessions, charger_id, user_id, start, loader.load_imputation_values(), models["preprocessor"]
            )
        except ValueError as error:
            st.error(str(error))
            return None
        st.session_state[state_key] = {
            "raw": raw,
            "processed": processed,
            "prediction": analytics.predict_session(models, processed),
            "start": start,
            "charger_id": charger_id,
            "user_id": user_id,
        }

    result = st.session_state.get(state_key)
    if result:
        describe_prediction(result, current_inputs=(charger_id, user_id, start))
    return result


def describe_prediction(result, current_inputs):
    """Say which session the shown prediction is for, and flag stale or history-less inputs."""

    user = "Unknown user" if result["user_id"] == u.UNKNOWN_USER_ID else f"User {result['user_id']}"
    st.caption(f"Prediction for Charger {result['charger_id']} · {user} · {result['start']:%a %d %b %Y %H:%M}")

    if current_inputs != (result["charger_id"], result["user_id"], result["start"]):
        st.info("The inputs have changed since this prediction. Press **Predict** to update it.")

    row = result["raw"].iloc[0]
    missing = []
    if not row["Charger_History_Available"]:
        missing.append("the charger")
    if result["user_id"] != u.UNKNOWN_USER_ID and not row["User_History_Available"]:
        missing.append("the user")
    if missing:
        st.info(
            f"No sessions of {' or '.join(missing)} were completed before this start time, so the missing history "
            "is filled with training medians and the prediction is less specific."
        )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_overview():
    st.title("EV Charging Usage Overview")
    st.markdown(" → ".join(f"**{step}**" if step == "Streamlit Dashboard" else step for step in FLOW_STEPS))

    kpis = analytics.usage_kpis(filtered)

    row1 = st.columns(4)
    row1[0].metric("Charging sessions", fmt_number(kpis["sessions"]))
    row1[1].metric("Total demand", f"{fmt_number(kpis['total_demand'])} kWh")
    row1[2].metric("Average demand / session", f"{kpis['avg_demand']:.2f} kWh")
    row1[3].metric("Average duration", f"{kpis['avg_duration_hours']:.1f} h")

    row2 = st.columns(4)
    row2[0].metric("Sessions per day", f"{kpis['sessions_per_day']:.0f}")
    row2[1].metric("Active chargers", fmt_number(kpis["chargers"]))
    row2[2].metric("Registered users", fmt_number(kpis["users"]))
    row2[3].metric(
        "High-demand sessions",
        f"{kpis['high_demand_share']:.1f}%",
        help=f"Sessions with demand ≥ {threshold:.2f} kWh (training median).",
    )

    st.divider()
    col1, col2 = st.columns([3, 2])

    with col1:
        monthly = analytics.demand_over_time(filtered, "MS")
        figure = go.Figure(
            go.Bar(
                x=monthly["StartDatetime"],
                y=monthly["Total_Demand"],
                marker=dict(color=PRIMARY, cornerradius=4),
                hovertemplate="%{x|%b %Y}<br>Total demand: %{y:,.0f} kWh<extra></extra>",
            )
        )
        figure.update_layout(title="Monthly charging demand (kWh)")
        figure.update_xaxes(dtick="M1", tickformat="%b\n%Y")
        show_chart(figure, legend=False)

    with col2:
        distribution = filtered["Demand"].clip(upper=filtered["Demand"].quantile(0.99))
        figure = px.histogram(distribution, nbins=50, color_discrete_sequence=[PRIMARY])
        figure.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#666666",
            annotation_text=f"High-demand threshold {threshold:.1f}",
            annotation_position="top right",
        )
        figure.update_traces(hovertemplate="Demand %{x}<br>Sessions: %{y:,}<extra></extra>", marker_line_width=0)
        figure.update_layout(
            title="Demand per session", xaxis_title="Demand (kWh, top 1% capped)", yaxis_title="Sessions"
        )
        show_chart(figure, legend=False)

    col3, col4 = st.columns(2)
    with col3:
        by_location = analytics.demand_by(filtered, "Location")
        show_chart(
            horizontal_bar(by_location, "Total_Demand", "Location", "Total demand by location (kWh)"),
            height=420,
            legend=False,
        )
    with col4:
        by_period = analytics.demand_by(filtered, "Time_Period")
        by_period["Time_Period"] = pd.Categorical(by_period["Time_Period"], u.TIME_PERIOD_ORDER, ordered=True)
        by_period = by_period.sort_values("Time_Period")
        figure = go.Figure(
            go.Bar(
                x=by_period["Time_Period"].astype(str),
                y=by_period["Sessions"],
                marker=dict(color=PRIMARY, cornerradius=4),
                hovertemplate="%{x}<br>Sessions: %{y:,}<extra></extra>",
                texttemplate="%{y:,}",
                textposition="outside",
                cliponaxis=False,
            )
        )
        figure.update_layout(title="Sessions by time of day")
        show_chart(figure, height=420, legend=False)

    with st.expander("Key observations"):
        top_location = by_location.sort_values("Total_Demand", ascending=False).iloc[0]
        busiest_period = by_period.sort_values("Sessions", ascending=False).iloc[0]
        st.markdown(
            f"- **{top_location['Location']}** chargers deliver the most energy "
            f"({top_location['Total_Demand']:,.0f} kWh, "
            f"{top_location['Total_Demand'] / kpis['total_demand'] * 100:.0f}% of the total).\n"
            f"- **{busiest_period['Time_Period']}** is the busiest time of day with {busiest_period['Sessions']:,} "
            "sessions.\n"
            f"- {kpis['unknown_user_share']:.1f}% of sessions come from unidentified users (User ID 0)."
        )


def page_location_charger():
    st.title("Charging Demand by Location and Charger")

    by_location = analytics.demand_by(filtered, "Location")

    metric = (
        st.segmented_control(
            "Measure",
            ["Total demand", "Average demand", "Sessions", "Sessions per charger"],
            default="Total demand",
        )
        or "Total demand"
    )
    metric_map = {
        "Total demand": ("Total_Demand", ",.0f", "Total demand (kWh)"),
        "Average demand": ("Avg_Demand", ".2f", "Average demand per session (kWh)"),
        "Sessions": ("Sessions", ",.0f", "Sessions"),
        "Sessions per charger": ("Sessions_Per_Charger", ",.1f", "Sessions per charger"),
    }
    column, value_format, title = metric_map[metric]

    col1, col2 = st.columns([3, 2])
    with col1:
        show_chart(
            horizontal_bar(by_location, column, "Location", f"{title} by location", value_format),
            height=460,
            legend=False,
        )

    with col2:
        by_type = analytics.demand_by(filtered, "Charger_Type_Label")
        show_chart(
            horizontal_bar(by_type, column, "Charger_Type_Label", f"{title} by charger type", value_format),
            height=220,
            legend=False,
        )
        by_company = analytics.demand_by(filtered, "Company_Label")
        show_chart(
            horizontal_bar(by_company, column, "Company_Label", f"{title} by company", value_format),
            height=220,
            legend=False,
        )

    st.subheader("Average demand: location × charger type")
    pivot = filtered.pivot_table(index="Location", columns="Charger_Type_Label", values="Demand", aggfunc="mean")
    counts = filtered.pivot_table(index="Location", columns="Charger_Type_Label", values="Demand", aggfunc="size")
    figure = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            customdata=counts.reindex_like(pivot).values,
            colorscale=SEQUENTIAL,
            xgap=2,
            ygap=2,
            hovertemplate="%{y} · %{x}<br>Average demand: %{z:.2f} kWh<br>Sessions: %{customdata:,}<extra></extra>",
            colorbar=dict(title="kWh"),
            texttemplate="%{z:.1f}",
        )
    )
    figure.update_yaxes(autorange="reversed", showgrid=False)
    show_chart(figure, height=480, legend=False)

    st.subheader("Charger utilisation")
    st.caption(
        "Busiest and least-used chargers for the current filters. Sessions per day uses the number of days with any "
        "activity in the selection."
    )
    utilisation = analytics.charger_utilisation(filtered)
    col3, col4 = st.columns(2)
    display_columns = {
        "ChargerID": "Charger",
        "Location": "Location",
        "Charger_Type_Label": "Type",
        "Company_Label": "Company",
        "Sessions": "Sessions",
        "Total_Demand": "Total kWh",
        "Avg_Demand": "Avg kWh",
        "Sessions_Per_Day": "Sessions/day",
    }
    column_config = {
        "Total kWh": st.column_config.NumberColumn(format="%.0f"),
        "Avg kWh": st.column_config.NumberColumn(format="%.2f"),
        "Sessions/day": st.column_config.NumberColumn(format="%.2f"),
    }
    with col3:
        st.markdown("**Top 15 chargers by total demand**")
        st.dataframe(
            utilisation.head(15)[list(display_columns)].rename(columns=display_columns),
            hide_index=True,
            width="stretch",
            column_config=column_config,
        )
    with col4:
        st.markdown("**15 least-used chargers (by sessions)**")
        st.dataframe(
            utilisation.sort_values("Sessions").head(15)[list(display_columns)].rename(columns=display_columns),
            hide_index=True,
            width="stretch",
            column_config=column_config,
        )

    with st.expander("Location summary table"):
        st.dataframe(
            by_location.sort_values("Total_Demand", ascending=False).rename(
                columns={
                    "Total_Demand": "Total kWh",
                    "Avg_Demand": "Avg kWh",
                    "Median_Demand": "Median kWh",
                    "High_Demand_Share": "High-demand %",
                    "Sessions_Per_Charger": "Sessions per charger",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Total kWh": st.column_config.NumberColumn(format="%.0f"),
                "Avg kWh": st.column_config.NumberColumn(format="%.2f"),
                "Median kWh": st.column_config.NumberColumn(format="%.2f"),
                "High-demand %": st.column_config.NumberColumn(format="%.1f"),
                "Sessions per charger": st.column_config.NumberColumn(format="%.1f"),
            },
        )


def page_time_trends():
    st.title("Time-Based Demand Trends")

    col1, col2 = st.columns([1, 3])
    granularity = col1.segmented_control("Granularity", ["Daily", "Weekly", "Monthly"], default="Weekly") or "Weekly"
    measure = (
        col2.segmented_control("Measure", ["Total demand", "Sessions", "Average demand"], default="Total demand")
        or "Total demand"
    )

    frequency = {"Daily": "D", "Weekly": "W-MON", "Monthly": "MS"}[granularity]
    column, label, value_format = {
        "Total demand": ("Total_Demand", "Total demand (kWh)", ",.0f"),
        "Sessions": ("Sessions", "Sessions", ",.0f"),
        "Average demand": ("Avg_Demand", "Average demand (kWh)", ".2f"),
    }[measure]

    series = analytics.demand_over_time(filtered, frequency)
    figure = go.Figure(
        go.Scatter(
            x=series["StartDatetime"],
            y=series[column],
            mode="lines",
            line=dict(color=PRIMARY, width=2),
            hovertemplate="%{x|%d %b %Y}<br>" + label + ": %{y:" + value_format + "}<extra></extra>",
        )
    )
    split_date = pd.Timestamp(metadata["split_cutoff"])
    figure.add_vline(x=split_date, line_dash="dot", line_color="#999999")
    figure.add_annotation(
        x=split_date,
        y=1,
        yref="paper",
        text="Train | Test",
        showarrow=False,
        yanchor="bottom",
        font=dict(color="#666666"),
    )
    figure.update_layout(title=f"{granularity} {label.lower()}", hovermode="x unified")
    show_chart(figure, height=400, legend=False)

    st.subheader("When do drivers charge?")
    heat_measure = (
        st.segmented_control("Heatmap value", ["Sessions", "Average demand"], default="Sessions") or "Sessions"
    )
    matrix = analytics.hour_weekday_matrix(filtered, heat_measure)
    unit = "sessions" if heat_measure == "Sessions" else "kWh"
    figure = go.Figure(
        go.Heatmap(
            z=matrix.values,
            x=[f"{hour:02d}:00" for hour in matrix.columns],
            y=matrix.index,
            colorscale=SEQUENTIAL,
            xgap=2,
            ygap=2,
            colorbar=dict(title=unit),
            hovertemplate="%{y} %{x}<br>" + heat_measure + ": %{z:,.2f}<extra></extra>",
        )
    )
    figure.update_yaxes(autorange="reversed", showgrid=False)
    show_chart(figure, height=360, legend=False)

    col3, col4 = st.columns(2)
    with col3:
        by_hour = (
            filtered.groupby("Start_Hour")
            .agg(Sessions=("Demand", "size"), Avg_Demand=("Demand", "mean"))
            .reindex(range(24))
            .reset_index()
        )
        figure = go.Figure(
            go.Bar(
                x=by_hour["Start_Hour"],
                y=by_hour["Avg_Demand"],
                marker=dict(color=PRIMARY, cornerradius=4),
                customdata=by_hour["Sessions"],
                hovertemplate="%{x}:00<br>Average demand: %{y:.2f} kWh<br>Sessions: %{customdata:,}<extra></extra>",
            )
        )
        figure.update_layout(title="Average demand by start hour (kWh)", xaxis_title="Start hour")
        figure.update_xaxes(dtick=2)
        show_chart(figure, legend=False)

    with col4:
        by_day = (
            filtered.groupby(["Start_Weekday", "Weekday_Name"])
            .agg(Sessions=("Demand", "size"), Avg_Demand=("Demand", "mean"))
            .reset_index()
        )
        figure = go.Figure(
            go.Bar(
                x=by_day["Weekday_Name"].str[:3],
                y=by_day["Sessions"],
                marker=dict(color=PRIMARY, cornerradius=4),
                customdata=by_day["Avg_Demand"],
                hovertemplate="%{x}<br>Sessions: %{y:,}<br>Average demand: %{customdata:.2f} kWh<extra></extra>",
            )
        )
        figure.update_layout(title="Sessions by weekday")
        show_chart(figure, legend=False)

    by_month_location = (
        filtered.groupby([pd.Grouper(key="StartDatetime", freq="MS"), "Location"])["Demand"].sum().reset_index()
    )
    top_locations = filtered.groupby("Location")["Demand"].sum().sort_values(ascending=False).head(5).index.tolist()
    by_month_location = by_month_location[by_month_location["Location"].isin(top_locations)]
    figure = px.line(
        by_month_location,
        x="StartDatetime",
        y="Demand",
        color="Location",
        category_orders={"Location": top_locations},
        color_discrete_sequence=SERIES,
    )
    figure.update_traces(line_width=2, hovertemplate="%{x|%b %Y}<br>%{y:,.0f} kWh<extra>%{fullData.name}</extra>")
    figure.update_layout(title="Monthly demand for the top 5 locations (kWh)", xaxis_title=None, yaxis_title=None)
    show_chart(figure, height=400)


def page_demand_prediction():
    st.title("Regression: Predicted Charging Demand")
    st.markdown(
        f"Predict the energy a new session will draw using the **{metadata['best_regression_model']}** model. "
        "The user's and charger's history is calculated from sessions completed before the chosen start time, "
        "exactly as in the training data."
    )

    result = run_prediction("reg")

    if result:
        prediction = result["prediction"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted demand", f"{prediction['demand']:.2f} kWh")
        col2.metric(
            "High-demand threshold",
            f"{threshold:.2f} kWh",
            help="Training-set median demand. Sessions at or above this are 'High Demand'.",
        )
        col3.metric(
            "Category",
            "High Demand" if prediction["demand"] >= threshold else "Normal Demand",
            help="From the regression estimate. The High-Demand Prediction page uses the dedicated classifier.",
        )

        col4, col5 = st.columns([2, 3])
        with col4:
            st.markdown("**Inputs used by the model**")
            st.dataframe(analytics.session_history_summary(result["raw"]), hide_index=True, width="stretch")
        with col5:
            explanation_panel("regression", result)

    st.divider()
    st.subheader("How accurate is the model on unseen sessions?")
    test = filtered_test.dropna(subset=["Predicted_Demand"])
    if test.empty:
        st.info("No test-set sessions match the current filters.")
        return

    errors = test["Demand"] - test["Predicted_Demand"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Test sessions (filtered)", fmt_number(len(test)))
    col2.metric("MAE", f"{errors.abs().mean():.2f} kWh")
    col3.metric("RMSE", f"{np.sqrt((errors ** 2).mean()):.2f} kWh")

    sample = test.sample(min(3000, len(test)), random_state=42)
    upper = float(np.nanpercentile(np.r_[sample["Demand"], sample["Predicted_Demand"]], 99.5))
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=sample["Demand"],
            y=sample["Predicted_Demand"],
            mode="markers",
            marker=dict(color=PRIMARY, size=8, opacity=0.35, line=dict(color="white", width=1)),
            hovertemplate="Actual: %{x:.2f} kWh<br>Predicted: %{y:.2f} kWh<extra></extra>",
            name="Session",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[0, upper],
            y=[0, upper],
            mode="lines",
            line=dict(color="#999999", dash="dash", width=1),
            name="Perfect prediction",
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        title="Actual vs predicted demand (test sessions)", xaxis_title="Actual (kWh)", yaxis_title="Predicted (kWh)"
    )
    figure.update_xaxes(range=[0, upper])
    figure.update_yaxes(range=[0, upper])
    show_chart(figure, height=460)


def page_high_demand_prediction():
    st.title("Classification: High-Demand Session Prediction")
    st.markdown(
        f"A session is **High Demand** when it draws at least **{threshold:.2f} kWh** (the training-set median). "
        f"The **{metadata['best_classification_model']}** classifier estimates the probability before the session "
        "starts."
    )

    result = run_prediction("clf")

    if result:
        prediction = result["prediction"]
        label = "High Demand" if prediction["high_demand"] else "Normal Demand"
        col1, col2 = st.columns(2)
        col1.metric("Predicted category", label)
        if prediction["probability"] is not None:
            col2.metric("Probability of high demand", f"{prediction['probability'] * 100:.1f}%")
            st.progress(prediction["probability"])

        col3, col4 = st.columns([2, 3])
        with col3:
            st.markdown("**Inputs used by the model**")
            st.dataframe(analytics.session_history_summary(result["raw"]), hide_index=True, width="stretch")
        with col4:
            explanation_panel("classification", result)

    st.divider()
    st.subheader("Classifier results on unseen sessions")
    test = filtered_test.dropna(subset=["Predicted_High_Demand"])
    if test.empty:
        st.info("No test-set sessions match the current filters.")
        return

    actual = test["High_Demand"].astype(int)
    predicted = test["Predicted_High_Demand"].astype(int)
    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{(tp + tn) / len(test) * 100:.1f}%")
    col2.metric("Precision", f"{tp / max(tp + fp, 1) * 100:.1f}%")
    col3.metric("Recall", f"{tp / max(tp + fn, 1) * 100:.1f}%")
    col4.metric("Test sessions (filtered)", fmt_number(len(test)))

    col5, col6 = st.columns(2)
    with col5:
        matrix = np.array([[tn, fp], [fn, tp]])
        figure = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Predicted Normal", "Predicted High"],
                y=["Actual Normal", "Actual High"],
                colorscale=SEQUENTIAL,
                showscale=False,
                xgap=2,
                ygap=2,
                texttemplate="%{z:,}",
                hovertemplate="%{y} · %{x}<br>Sessions: %{z:,}<extra></extra>",
            )
        )
        figure.update_yaxes(autorange="reversed", showgrid=False)
        figure.update_layout(title="Confusion matrix")
        show_chart(figure, height=380, legend=False)

    with col6:
        if test["High_Demand_Probability"].between(0, 1).all():
            figure = px.histogram(
                test,
                x="High_Demand_Probability",
                color="Demand_Category",
                nbins=40,
                barmode="overlay",
                opacity=0.6,
                color_discrete_map=CLASS_COLORS,
                category_orders={"Demand_Category": ["Normal Demand", "High Demand"]},
            )
            figure.update_layout(
                title="Predicted probability by actual category",
                xaxis_title="Predicted probability of high demand",
                yaxis_title="Sessions",
            )
            figure.update_traces(marker_line_width=0)
            show_chart(figure, height=380)


def page_model_performance():
    st.title("Model Performance Comparison")
    st.caption(
        f"Chronological split: trained on {metadata['train_records']:,} sessions before "
        f"{pd.Timestamp(metadata['split_cutoff']):%d %b %Y}, tested on the {metadata['test_records']:,} later sessions."
    )

    regression = loader.load_csv(u.REGRESSION_COMPARISON_FILE)
    classification = loader.load_csv(u.CLASSIFICATION_COMPARISON_FILE)

    tab1, tab2, tab3 = st.tabs(["Regression", "Classification", "Forecasting"])

    with tab3:
        forecast_comparison = loader.load_csv(u.FORECAST_COMPARISON_FILE)
        if forecast_comparison is None:
            st.info("Forecasting results have not been built yet. Run `python main.py --steps forecast`.")
        else:
            best = forecast_comparison.sort_values("Backtest RMSE").iloc[0]
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Best model", best["Model"])
            col2.metric("1-week-ahead MAPE", f"{best['Backtest MAPE (%)']:.1f}%")
            col3.metric("1-week-ahead RMSE", f"{best['Backtest RMSE']:,.0f} kWh/day")
            col4.metric("60-day holdout MAPE", f"{best['Holdout MAPE (%)']:.1f}%")
            st.dataframe(
                forecast_comparison.sort_values("Backtest RMSE"),
                hide_index=True,
                width="stretch",
                column_config={
                    c: st.column_config.NumberColumn(format="%.3f") for c in forecast_comparison.columns if c != "Model"
                },
            )
            st.caption(
                "Daily total demand. Holdout: trained to 1 Aug 2022, forecasting the last 60 days in one go. "
                "Backtest: refit weekly and forecast the next 7 days, 8 weeks pooled. "
                "Negative holdout R² comes from the September 2022 drop in demand, which no model could anticipate "
                "(see notebook 08)."
            )
            show_chart(
                horizontal_bar(
                    forecast_comparison, "Backtest MAPE (%)", "Model", "1-week-ahead MAPE (%, lower is better)", ".1f"
                ),
                height=300,
                legend=False,
            )

    with tab1:
        best = regression.loc[regression["RMSE"].idxmin()]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Best model", best["Model"])
        col2.metric("RMSE", f"{best['RMSE']:.3f} kWh")
        col3.metric("MAE", f"{best['MAE']:.3f} kWh")
        col4.metric("R²", f"{best['R2']:.3f}")

        st.dataframe(
            regression.drop(columns="Training_Time_Seconds", errors="ignore"),
            hide_index=True,
            width="stretch",
            column_config={name: st.column_config.NumberColumn(format="%.4f") for name in ["MAE", "MSE", "RMSE", "R2"]},
        )

        col5, col6 = st.columns(2)
        with col5:
            show_chart(horizontal_bar(regression, "RMSE", "Model", "RMSE (kWh, lower is better)", ".3f"), legend=False)
        with col6:
            show_chart(horizontal_bar(regression, "R2", "Model", "R² (higher is better)", ".3f"), legend=False)

    with tab2:
        best = classification.iloc[0]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Best model", best["Model"])
        col2.metric("F1-score", f"{best['F1-score']:.3f}")
        col3.metric("ROC-AUC", f"{best['ROC-AUC']:.3f}")
        col4.metric("Accuracy", f"{best['Accuracy']:.3f}")

        metric_columns = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
        st.dataframe(
            classification.drop(columns="Training_Time_Seconds", errors="ignore"),
            hide_index=True,
            width="stretch",
            column_config={name: st.column_config.NumberColumn(format="%.4f") for name in metric_columns},
        )
        st.caption(
            f"SVM is trained on a stratified sample of {metadata['svm_training_sample']:,} sessions because of its "
            "training cost. "
            "Classes are balanced (≈1:1) by the median split, so resampling (Random Oversampling / SMOTE / ADASYN) was "
            "tested in notebook 06 and not needed."
        )

        resampling = loader.load_csv(u.RESAMPLING_COMPARISON_FILE)
        if resampling is not None:
            with st.expander(f"Class imbalance check: resampling techniques with {best['Model']}"):
                st.dataframe(
                    resampling,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        name: st.column_config.NumberColumn(format="%.4f")
                        for name in metric_columns
                        if name in resampling.columns
                    },
                )
                st.caption(
                    "Applied to the training data only; the test set is never resampled. No technique improves "
                    "F1 by more than 0.002, and ADASYN generates no samples when the classes are already balanced."
                )

        long = classification.melt(id_vars="Model", value_vars=metric_columns, var_name="Metric", value_name="Score")
        figure = px.bar(
            long,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=SERIES,
            category_orders={"Metric": metric_columns, "Model": classification["Model"].tolist()},
        )
        figure.update_traces(marker_cornerradius=4, hovertemplate="%{x}<br>%{fullData.name}: %{y:.3f}<extra></extra>")
        figure.update_layout(
            title="Classification metrics by model (test set)", xaxis_title=None, yaxis_title="Score", bargroupgap=0.05
        )
        lower = max(0, long["Score"].min() - 0.05)
        figure.update_yaxes(range=[lower, 1])
        show_chart(figure, height=420)
        st.caption(f"The y-axis starts at {lower:.2f} to make the differences between models visible.")

        roc = loader.load_csv(u.ROC_CURVES_FILE)
        if roc is not None:
            auc = classification.set_index("Model")["ROC-AUC"]
            order = classification["Model"].tolist()
            figure = go.Figure()
            for index, name in enumerate(order):
                curve = roc[roc["Model"] == name]
                figure.add_trace(
                    go.Scatter(
                        x=curve["FPR"],
                        y=curve["TPR"],
                        mode="lines",
                        line=dict(color=SERIES[index % len(SERIES)], width=2),
                        name=f"{name} (AUC {auc[name]:.3f})",
                        hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra>" + name + "</extra>",
                    )
                )
            figure.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(color="#999999", dash="dash", width=1),
                    name="Random guess",
                    hoverinfo="skip",
                )
            )
            figure.update_layout(
                title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate"
            )
            show_chart(figure, height=480)


def importance_section(path, task):
    table = loader.load_csv(path)
    if table is None:
        st.info("Feature importance has not been calculated yet.")
        return

    top_n = st.slider("Features to show", 5, 30, 15, key=f"{task}_top_n")
    score_label = "Increase in RMSE (kWh)" if task == "regression" else "Drop in ROC-AUC"

    col1, col2 = st.columns(2)
    with col1:
        top = table.head(top_n)
        show_chart(
            horizontal_bar(
                top,
                "Permutation_Mean",
                "Label",
                f"Permutation importance: {score_label}",
                ".4f",
                error="Permutation_Std",
            ),
            height=max(360, top_n * 26),
            legend=False,
        )
    with col2:
        if "Model_Importance" in table.columns:
            top = table.sort_values("Model_Importance", ascending=False).head(top_n)
            show_chart(
                horizontal_bar(
                    top,
                    "Model_Importance",
                    "Label",
                    "Built-in model importance (share of total)",
                    ".1%",
                    color=SERIES[2],
                ),
                height=max(360, top_n * 26),
                legend=False,
            )


def page_feature_importance():
    st.title("Feature Importance")
    st.markdown(
        "**Permutation importance** shuffles one feature at a time on test sessions and measures how much the model "
        "gets worse. "
        "**Built-in importance** is how much each feature is used inside the tree model."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            f"Regression · {metadata['best_regression_model']}",
            f"Classification · {metadata['best_classification_model']}",
            "High vs normal demand sessions",
        ]
    )

    with tab1:
        importance_section(u.REGRESSION_IMPORTANCE_FILE, "regression")
    with tab2:
        importance_section(u.CLASSIFICATION_IMPORTANCE_FILE, "classification")

    with tab3:
        st.markdown(
            "Average values of key factors for **high-demand** and **normal-demand** sessions (current filters, real "
            "units)."
        )
        factors = {
            "User_Past_Avg_Demand": "User past avg demand (kWh)",
            "Charger_Past_Avg_Demand": "Charger past avg demand (kWh)",
            "User_Past_Avg_Duration": "User past avg duration (min)",
            "Charger_Past_Avg_Duration": "Charger past avg duration (min)",
            "User_Past_Session_Count": "User past sessions",
            "Charger_Past_Session_Count": "Charger past sessions",
            "Start_Hour": "Start hour",
            "Is_Weekend": "Weekend share",
            "Is_Unknown_User": "Unknown-user share",
            "Duration_Hours": "Session duration (h)",
        }
        profile = filtered.groupby("Demand_Category")[list(factors)].mean().T
        profile = profile.reindex(columns=["Normal Demand", "High Demand"])
        profile["Difference"] = profile["High Demand"] - profile["Normal Demand"]
        profile.index = [factors[name] for name in profile.index]
        st.dataframe(
            profile,
            width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.2f") for c in profile.columns},
        )
        st.caption(
            "Session duration is only known after the session ends, so it is shown for context and is not a model "
            "input."
        )

        col1, col2 = st.columns(2)
        with col1:
            share = analytics.demand_by(filtered, "Location")
            show_chart(
                horizontal_bar(
                    share, "High_Demand_Share", "Location", "High-demand share by location (%)", ".1f", color=SERIES[1]
                ),
                height=440,
                legend=False,
            )
        with col2:
            by_period = analytics.demand_by(filtered, "Time_Period")
            show_chart(
                horizontal_bar(
                    by_period,
                    "High_Demand_Share",
                    "Time_Period",
                    "High-demand share by time of day (%)",
                    ".1f",
                    color=SERIES[1],
                ),
                height=260,
                legend=False,
            )
            by_type = analytics.demand_by(filtered, "Charger_Type_Label")
            show_chart(
                horizontal_bar(
                    by_type,
                    "High_Demand_Share",
                    "Charger_Type_Label",
                    "High-demand share by charger type (%)",
                    ".1f",
                    color=SERIES[1],
                ),
                height=180,
                legend=False,
            )


def page_explanations():
    st.title("Model Explanations: SHAP and LIME")
    st.markdown(
        "**SHAP** splits each prediction into contributions from every feature, starting from the model's average "
        "prediction. "
        f"Values are pre-calculated for {metadata['shap_sample_size']} random test sessions. "
        "**LIME** explains one session at a time with a simple local model and readable rules in real units."
    )

    shap_data = loader.load_shap()
    if shap_data is None:
        st.info("SHAP values have not been calculated yet. Run `python main.py --steps models`.")
        return

    task_label = (
        st.segmented_control(
            "Model",
            [
                f"Regression · {metadata['best_regression_model']}",
                f"Classification · {metadata['best_classification_model']}",
            ],
            default=f"Regression · {metadata['best_regression_model']}",
        )
        or f"Regression · {metadata['best_regression_model']}"
    )
    task = "regression" if task_label.startswith("Regression") else "classification"

    if f"{task}_values" not in shap_data:
        st.info("SHAP is not available for this model type.")
        return

    values = shap_data[f"{task}_values"]
    base = float(shap_data[f"{task}_base"])
    feature_names = list(shap_data["feature_names"])
    labels = [u.readable_feature_name(name) for name in feature_names]
    X = shap_data["X"]
    unit = "kWh" if task == "regression" else "probability"

    # Undo the scaling of numeric features so values are shown in real units
    scaler = loader.load_models()["preprocessor"].named_transformers_["num"]
    X_real = X.copy()
    numeric_count = len(scaler.mean_)
    X_real[:, :numeric_count] = X[:, :numeric_count] * scaler.scale_ + scaler.mean_

    tab1, tab2, tab3, tab4 = st.tabs(
        ["SHAP: global importance", "SHAP: dependence", "SHAP: single session", "LIME: single session"]
    )

    with tab1:
        importance = pd.DataFrame({"Label": labels, "Mean_Abs_SHAP": np.abs(values).mean(axis=0)})
        importance = importance.sort_values("Mean_Abs_SHAP", ascending=False).head(15)
        col1, col2 = st.columns(2)
        with col1:
            show_chart(
                horizontal_bar(importance, "Mean_Abs_SHAP", "Label", f"Mean |SHAP| ({unit})", ".3f"),
                height=480,
                legend=False,
            )
        with col2:
            import matplotlib.pyplot as plt
            import shap

            figure = plt.figure()
            shap.summary_plot(values, X, feature_names=labels, max_display=15, show=False, plot_size=(7, 6))
            plt.title("SHAP summary (each dot is one session)", fontsize=11)
            plt.tight_layout()
            st.pyplot(figure, clear_figure=True)
        st.caption(
            "In the summary plot, red means a high feature value and blue a low one; the x-position shows the push on "
            "the prediction."
        )

    with tab2:
        order = np.argsort(-np.abs(values).mean(axis=0))
        numeric_options = [index for index in order if feature_names[index].startswith("num__")]
        choice = st.selectbox("Feature", numeric_options, format_func=lambda index: labels[index])
        figure = go.Figure(
            go.Scatter(
                x=X_real[:, choice],
                y=values[:, choice],
                mode="markers",
                marker=dict(color=PRIMARY, size=8, opacity=0.5, line=dict(color="white", width=1)),
                hovertemplate=labels[choice] + ": %{x:.2f}<br>SHAP: %{y:+.3f}<extra></extra>",
            )
        )
        figure.add_hline(y=0, line_color="#c2c2c2", line_width=1)
        figure.update_layout(
            title=f"How {labels[choice].lower()} affects the prediction",
            xaxis_title=labels[choice],
            yaxis_title=f"SHAP value ({unit})",
        )
        show_chart(figure, height=440, legend=False)

    with tab3:
        row_index = shap_data["row_index"]
        details = sessions.loc[row_index, ["StartDatetime", "ChargerID", "UserID", "Location", "Demand"]].reset_index(
            drop=True
        )
        options = list(range(len(details)))
        selected = st.selectbox(
            "Test session",
            options,
            format_func=lambda i: (
                f"{details.loc[i, 'StartDatetime']:%d %b %Y %H:%M} · Charger {details.loc[i, 'ChargerID']} · "
                f"{details.loc[i, 'Location']} · actual {details.loc[i, 'Demand']:.2f} kWh"
            ),
        )
        prediction = base + values[selected].sum()
        col1, col2, col3 = st.columns(3)
        col1.metric("Baseline (average prediction)", f"{base:.3f}")
        col2.metric("Model output for this session", f"{prediction:.3f}")
        col3.metric("Actual demand", f"{details.loc[selected, 'Demand']:.2f} kWh")
        table = analytics.top_shap_contributions(values[selected], feature_names, X[selected])
        show_chart(contribution_chart(table, "Feature contributions for this session", unit), height=460, legend=False)

    with tab4:
        row_index = shap_data["row_index"]
        details = sessions.loc[row_index].reset_index()
        selected = st.selectbox(
            "Test session",
            list(range(len(details))),
            format_func=lambda i: (
                f"{details.loc[i, 'StartDatetime']:%d %b %Y %H:%M} · Charger {details.loc[i, 'ChargerID']} · "
                f"{details.loc[i, 'Location']} · actual {details.loc[i, 'Demand']:.2f} kWh"
            ),
            key="lime_session",
        )
        col1, col2 = st.columns(2)
        col1.metric("Actual demand", f"{details.loc[selected, 'Demand']:.2f} kWh")
        col2.metric("Actual category", details.loc[selected, "Demand_Category"])
        show_lime_explanation(task, details.loc[[selected]], key="page")
        st.caption(
            "Compare with the SHAP single-session tab: both methods usually agree on the strongest factors, "
            "but LIME groups values into ranges and is an approximation, so weights differ."
        )


@st.cache_data(show_spinner=False)
def cached_daily_series(start_times, demand, measure):
    frame = pd.DataFrame({"StartDatetime": start_times, "Demand": demand})
    # Only drop the partial first day when the selection starts on the dataset's first day
    drop_first = frame["StartDatetime"].min().normalize() == sessions["Start_Date"].min()
    return fc.build_daily_series(frame, measure=measure, drop_partial_first_day=drop_first)


@st.cache_data(show_spinner="Fitting the forecasting model ...")
def cached_forecast(series, model_name, horizon):
    return fc.forecast(series, model_name, horizon)


@st.cache_data(show_spinner="Back-testing all four models (about 10–20 seconds) ...")
def cached_backtest(series):
    return fc.rolling_backtest(series, folds=8, horizon=7)


def page_forecast():
    st.title("Demand Forecasting")
    st.markdown(
        "Forecast daily charging demand for the sessions selected in the sidebar: all sessions, or one location, "
        "charger type, company or time of day. Models are refitted on the selected history each time."
    )

    col1, col2, col3 = st.columns([2, 2, 3])
    measure_label = (
        col1.segmented_control("Forecast", ["Demand (kWh)", "Sessions"], default="Demand (kWh)") or "Demand (kWh)"
    )
    measure = "Demand" if measure_label.startswith("Demand") else "Sessions"
    unit = "kWh" if measure == "Demand" else "sessions"
    model_name = col2.selectbox(
        "Model",
        fc.MODEL_NAMES,
        index=fc.MODEL_NAMES.index("Holt-Winters"),
        help="Holt-Winters had the lowest error in notebook 08 (holdout and rolling backtest).",
    )
    horizon = col3.slider("Days ahead", 7, 90, 30, step=7)

    if filtered.empty:
        st.warning("No sessions match the current filters.")
        return

    series = cached_daily_series(filtered["StartDatetime"].to_numpy(), filtered["Demand"].to_numpy(), measure)

    if len(series) < 90:
        st.warning("Select at least 90 days of history in the sidebar date range to forecast.")
        return

    result = cached_forecast(series, model_name, horizon)

    recent = series.iloc[-30:].mean()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"Forecast total, next {horizon} days", f"{result['yhat'].sum():,.0f} {unit}")
    col2.metric(
        "Forecast per day",
        f"{result['yhat'].mean():,.0f} {unit}",
        delta=f"{(result['yhat'].mean() / recent - 1) * 100:+.1f}% vs last 30 days" if recent > 0 else None,
        delta_color="off",
    )
    peak = result["yhat"].idxmax()
    col3.metric("Busiest forecast day", f"{peak:%a %d %b}", help=f"{result['yhat'].max():,.0f} {unit}")
    col4.metric("History used", f"{len(series)} days")

    history = series.iloc[-120:]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=list(result.index) + list(result.index[::-1]),
            y=list(result["upper"]) + list(result["lower"][::-1]),
            fill="toself",
            fillcolor="rgba(37,125,224,0.15)",
            line=dict(width=0),
            name="80% interval",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=history.index,
            y=history,
            mode="lines",
            line=dict(color="#666666", width=2),
            name="Actual",
            hovertemplate="%{x|%a %d %b %Y}<br>Actual: %{y:,.0f} " + unit + "<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=result.index,
            y=result["yhat"],
            mode="lines",
            line=dict(color=PRIMARY, width=2),
            name=f"{model_name} forecast",
            customdata=np.c_[result["lower"], result["upper"]],
            hovertemplate="%{x|%a %d %b %Y}<br>Forecast: %{y:,.0f} "
            + unit
            + "<br>80% interval: %{customdata[0]:,.0f} – %{customdata[1]:,.0f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Daily {measure_label.lower()}: last 120 days and next {horizon} days", hovermode="x unified"
    )
    show_chart(figure, height=440)

    col5, col6 = st.columns([2, 3])
    with col5:
        weekday = result.groupby(result.index.day_of_week)["yhat"].mean().reindex(range(7))
        figure = go.Figure(
            go.Bar(
                x=[name[:3] for name in u.WEEKDAY_NAMES],
                y=weekday.to_numpy(),
                marker=dict(color=PRIMARY, cornerradius=4),
                hovertemplate="%{x}<br>Average forecast: %{y:,.0f} " + unit + "<extra></extra>",
            )
        )
        figure.update_layout(title=f"Average forecast by weekday ({unit})")
        show_chart(figure, height=320, legend=False)
    with col6:
        table = result.rename(columns={"yhat": "Forecast", "lower": "Lower 80%", "upper": "Upper 80%"})
        table.index = table.index.strftime("%a %d %b %Y")
        st.dataframe(
            table,
            width="stretch",
            height=320,
            column_config={c: st.column_config.NumberColumn(format="%.0f") for c in table.columns},
        )
        st.download_button(
            "Download forecast (CSV)",
            result.rename(columns={"yhat": "forecast"}).to_csv().encode("utf-8"),
            file_name=f"ev_{measure.lower()}_forecast_{horizon}d.csv",
            mime="text/csv",
        )

    with st.expander("How accurate is this forecast? Back-test all models on the selected series"):
        st.caption("Each of the last 8 weeks is forecast one week ahead from all earlier data, then errors are pooled.")
        if len(series) < 8 * 7 + 28 + 1:
            st.info("The selected history is too short for an 8-week backtest.")
        elif st.toggle("Run backtest", key="run_backtest", help="Results are kept until the selection changes."):
            metrics, forecasts = cached_backtest(series)
            st.dataframe(
                metrics,
                hide_index=True,
                width="stretch",
                column_config={
                    c: st.column_config.NumberColumn(format="%.3f") for c in ["MAE", "RMSE", "MAPE (%)", "R2"]
                },
            )
            figure = go.Figure()
            first_day, last_day = forecasts["Date"].min(), forecasts["Date"].max()
            actual = series.loc[first_day:last_day]
            figure.add_trace(
                go.Scatter(x=actual.index, y=actual, mode="lines", line=dict(color="#666666", width=2), name="Actual")
            )
            for index, name in enumerate(fc.MODEL_NAMES):
                group = forecasts[forecasts["Model"] == name]
                figure.add_trace(
                    go.Scatter(
                        x=group["Date"],
                        y=group["yhat"],
                        mode="lines",
                        line=dict(color=SERIES[index], width=2),
                        name=name,
                        hovertemplate="%{x|%d %b}<br>%{y:,.0f}<extra>" + name + "</extra>",
                    )
                )
            figure.update_layout(title="One-week-ahead backtest forecasts", hovermode="x unified")
            show_chart(figure, height=380)


PAGE_FUNCTIONS = {
    "Overview": page_overview,
    "Location & Charger": page_location_charger,
    "Time Trends": page_time_trends,
    "Demand Prediction": page_demand_prediction,
    "High-Demand Prediction": page_high_demand_prediction,
    "Demand Forecast": page_forecast,
    "Model Performance": page_model_performance,
    "Feature Importance": page_feature_importance,
    "Explanations (SHAP & LIME)": page_explanations,
}

PAGE_FUNCTIONS[page]()
