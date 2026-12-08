import streamlit as st
import pandas as pd
from pathlib import Path
import plotly.express as px

# ------------------------------------------------------------
# PAGE SETTINGS
# ------------------------------------------------------------
st.set_page_config(
    page_title="Hypertension Risk Analytics",
    page_icon="❤️",
    layout="wide"
)

# Consistent chart settings
CHART_TEMPLATE = "plotly_white"
OUTCOME_ORDER = ["No", "Yes"]

# ------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------
@st.cache_data
def load_data(file_source):
    return pd.read_csv(file_source)

st.sidebar.title("❤️ Hypertension Analytics")
uploaded_file = st.sidebar.file_uploader(
    "Upload the hypertension CSV",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = load_data(uploaded_file)
    else:
        local_csv = Path(__file__).with_name("hypertension_dataset_5000 (1).csv")
        if not local_csv.exists():
            st.title("Hypertension Risk Analytics")
            st.warning(
                "Upload your hypertension CSV in the sidebar, or place "
                "'hypertension_dataset_5000 (1).csv' beside app.py."
            )
            st.stop()
        df = load_data(str(local_csv))
except Exception as error:
    st.error(f"The dataset could not be loaded: {error}")
    st.stop()

# Validate essential fields; optional analysis fields are handled separately.
if "Hypertension" not in df.columns:
    st.error("The dataset must contain a 'Hypertension' column.")
    st.stop()

df = df.copy()
df["Hypertension"] = (
    df["Hypertension"].astype("string").str.strip().str.title()
)
if "Age" in df.columns:
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

# Age bands for descriptive analysis
if "Age" in df.columns:
    age_bins = [0, 30, 45, 60, 75, float("inf")]
    age_labels = ["30 or below", "31–45", "46–60", "61–75", "Above 75"]
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=age_bins,
        labels=age_labels,
        include_lowest=True
    )

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def percentage_yes(series):
    valid = series.dropna()
    if valid.empty:
        return 0.0
    return float(valid.eq("Yes").mean() * 100)


def category_summary(data, column):
    clean = data.dropna(subset=[column, "Hypertension"]).copy()
    if clean.empty:
        return pd.DataFrame(columns=[column, "Records", "Hypertension Yes",
                                     "Hypertension rate (%)"])
    summary = (
        clean.groupby(column, observed=True)
        .agg(
            Records=("Hypertension", "size"),
            **{"Hypertension Yes": ("Hypertension", lambda x: x.eq("Yes").sum())}
        )
        .reset_index()
    )
    summary["Hypertension rate (%)"] = (
        summary["Hypertension Yes"] / summary["Records"] * 100
    ).round(1)
    return summary


def show_chart(fig, chart_key):
    fig.update_layout(
        template=CHART_TEMPLATE,
        margin=dict(l=20, r=20, t=55, b=20),
        legend_title_text=""
    )
    st.plotly_chart(fig, use_container_width=True, key=chart_key)


# ------------------------------------------------------------
# NAVIGATION
# ------------------------------------------------------------
page = st.sidebar.radio(
    "Navigate",
    [
        "Home", "Dataset", "Hypertension Overview", "Age Analysis",
        "Lifestyle Analysis", "Data Quality", "About"
    ]
)
st.sidebar.caption("Exploratory analysis only — not a medical diagnosis.")

# ------------------------------------------------------------
# HOME
# ------------------------------------------------------------
if page == "Home":
    st.title("Hypertension Risk Analytics Dashboard")
    st.write(
        "An interactive Streamlit application for exploring patterns "
        "in the supplied hypertension dataset."
    )
    st.info(
        "This application presents descriptive statistics and exploratory "
        "visualisations. It does not diagnose hypertension or predict an "
        "individual's medical risk."
    )

    yes_count = int(df["Hypertension"].eq("Yes").sum())
    no_count = int(df["Hypertension"].eq("No").sum())
    known = yes_count + no_count
    yes_rate = yes_count / known * 100 if known else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Hypertension: Yes", f"{yes_count:,}")
    c3.metric("Hypertension: No", f"{no_count:,}")
    c4.metric("Yes among labelled records", f"{yes_rate:.1f}%")

    st.subheader("Explore the dashboard")
    st.markdown(
        "- **Dataset:** inspect records and select columns.\n"
        "- **Hypertension Overview:** explore the outcome distribution.\n"
        "- **Age Analysis:** compare outcome rates across age bands.\n"
        "- **Lifestyle Analysis:** compare selected lifestyle and family-history groups.\n"
        "- **Data Quality:** review missing values and duplicate records."
    )
    st.caption(
        f"Dataset dimensions: {df.shape[0]:,} rows × {df.shape[1]:,} columns."
    )

# ------------------------------------------------------------
# DATASET
# ------------------------------------------------------------
elif page == "Dataset":
    st.title("Dataset Explorer")
    st.write("Select columns and optionally filter the displayed records.")

    selected_columns = st.multiselect(
        "Choose columns to display",
        options=list(df.columns),
        default=list(df.columns[:min(8, len(df.columns))])
    )
    outcome_filter = st.multiselect(
        "Filter by hypertension outcome",
        options=["No", "Yes"],
        default=["No", "Yes"]
    )
    view = df[df["Hypertension"].isin(outcome_filter)]
    if selected_columns:
        st.dataframe(
            view[selected_columns],
            use_container_width=True,
            height=430
        )
        st.caption(f"Showing {len(view):,} of {len(df):,} records.")
    else:
        st.warning("Select at least one column to display.")

    st.download_button(
        "Download filtered data as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="hypertension_dataset_export.csv",
        mime="text/csv"
    )

# ------------------------------------------------------------
# HYPERTENSION OVERVIEW
# ------------------------------------------------------------
elif page == "Hypertension Overview":
    st.title("Hypertension Overview")
    counts = (
        df["Hypertension"].value_counts()
        .reindex(OUTCOME_ORDER, fill_value=0)
        .rename_axis("Outcome")
        .reset_index(name="Number of records")
    )
    yes_count = int(df["Hypertension"].eq("Yes").sum())
    no_count = int(df["Hypertension"].eq("No").sum())
    known = yes_count + no_count

    left, right = st.columns(2)
    with left:
        st.subheader("Outcome composition")
        donut = px.pie(
            counts,
            names="Outcome",
            values="Number of records",
            hole=0.58,
            color="Outcome",
            color_discrete_map={"No": "#6B9AC4", "Yes": "#E07A5F"},
            title="Hypertension labels"
        )
        donut.update_traces(
            textinfo="percent+label",
            hovertemplate="%{label}<br>Records: %{value:,}<br>Share: %{percent}<extra></extra>"
        )
        show_chart(donut, "outcome_donut")

    with right:
        st.subheader("Record counts")
        bars = px.bar(
            counts,
            x="Outcome",
            y="Number of records",
            color="Outcome",
            color_discrete_map={"No": "#6B9AC4", "Yes": "#E07A5F"},
            text="Number of records",
            title="Number of records by outcome"
        )
        bars.update_traces(
            textposition="outside",
            hovertemplate="Outcome: %{x}<br>Records: %{y:,}<extra></extra>"
        )
        show_chart(bars, "outcome_bar")

    if known:
        st.write(
            f"Among {known:,} records labelled Yes or No, "
            f"{yes_count:,} ({yes_count / known:.1%}) are labelled Yes "
            f"and {no_count:,} ({no_count / known:.1%}) are labelled No."
        )
    st.caption("Hover over chart segments or bars to inspect exact counts.")

# ------------------------------------------------------------
# AGE ANALYSIS
# ------------------------------------------------------------
elif page == "Age Analysis":
    st.title("Age Analysis")
    if "Age" not in df.columns:
        st.warning("The dataset does not contain an Age column.")
    else:
        age_data = df.dropna(subset=["Age_Group", "Hypertension"]).copy()
        age_summary = category_summary(age_data, "Age_Group")

        if age_summary.empty:
            st.warning("There are no usable age and outcome values.")
        else:
            st.write(
                "Explore the number of records and the percentage labelled "
                "Yes in each age band. Hover over the marks for details."
            )
            metric_choice = st.radio(
                "Choose the measure",
                ["Hypertension rate (%)", "Records", "Hypertension Yes"],
                horizontal=True
            )
            fig = px.bar(
                age_summary,
                x="Age_Group",
                y=metric_choice,
                color="Age_Group",
                text=metric_choice,
                title=f"{metric_choice} by age group",
                hover_data={
                    "Records": True,
                    "Hypertension Yes": True,
                    "Hypertension rate (%)": ":.1f"
                }
            )
            fig.update_traces(textposition="outside")
            show_chart(fig, "age_group_bar")

            line = px.line(
                age_summary,
                x="Age_Group",
                y="Hypertension rate (%)",
                markers=True,
                title="Hypertension label rate across age groups",
                hover_data=["Records", "Hypertension Yes"]
            )
            show_chart(line, "age_group_line")
            st.dataframe(age_summary, use_container_width=True)

    st.caption(
        "Age bands are used for descriptive comparison. These results do not "
        "show that age alone causes hypertension."
    )

# ------------------------------------------------------------
# LIFESTYLE ANALYSIS
# ------------------------------------------------------------
elif page == "Lifestyle Analysis":
    st.title("Lifestyle and Family History")
    choices = {
        "Physical activity": "Physical_Activity",
        "Salt intake": "Salt_Intake",
        "Family history of hypertension": "Family_History_HTN"
    }
    available = {label: col for label, col in choices.items() if col in df.columns}

    if not available:
        st.warning(
            "No recognised lifestyle/family-history columns were found. "
            "Check the dataset column names."
        )
    else:
        selected_label = st.selectbox("Choose a factor", list(available.keys()))
        selected_column = available[selected_label]
        summary = category_summary(df, selected_column)

        if summary.empty:
            st.warning("There are no usable values for this comparison.")
        else:
            st.subheader(f"Hypertension rate by {selected_label.lower()}")
            fig = px.bar(
                summary,
                x="Hypertension rate (%)",
                y=selected_column,
                orientation="h",
                color="Hypertension rate (%)",
                color_continuous_scale="Teal",
                text="Hypertension rate (%)",
                title=f"Percentage labelled Yes by {selected_label.lower()}",
                hover_data=["Records", "Hypertension Yes"]
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            show_chart(fig, "lifestyle_rate_bar")

            st.subheader("Group sizes")
            group_fig = px.bar(
                summary,
                x=selected_column,
                y="Records",
                color=selected_column,
                text="Records",
                title=f"Number of records in each {selected_label.lower()} group"
            )
            group_fig.update_traces(textposition="outside")
            show_chart(group_fig, "lifestyle_group_size")
            st.dataframe(summary, use_container_width=True)

    st.caption(
        "These are observed associations in this dataset, not evidence of "
        "cause and effect. Consider group sizes and missing values."
    )

# ------------------------------------------------------------
# DATA QUALITY
# ------------------------------------------------------------
elif page == "Data Quality":
    st.title("Data Quality")
    quality = pd.DataFrame({
        "Column": df.columns,
        "Missing values": df.isna().sum().values,
        "Missing (%)": (df.isna().mean() * 100).round(2).values,
        "Non-missing values": df.notna().sum().values
    }).sort_values("Missing (%)", ascending=False)

    st.subheader("Missing values by column")
    missing_fig = px.bar(
        quality,
        x="Column",
        y="Missing (%)",
        color="Missing (%)",
        color_continuous_scale="Oranges",
        title="Percentage of missing values in each column",
        hover_data=["Missing values", "Non-missing values"]
    )
    missing_fig.update_layout(xaxis_tickangle=-35)
    show_chart(missing_fig, "missing_values_bar")
    st.dataframe(quality, use_container_width=True)

    duplicate_count = int(df.duplicated().sum())
    q1, q2 = st.columns(2)
    q1.metric("Exact duplicate rows", f"{duplicate_count:,}")
    q2.metric("Columns containing missing values", f"{int(df.isna().any().sum()):,}")

    st.warning(
        "This page reports missingness; it does not impute missing values. "
        "Document and justify any treatment before modelling or further analysis."
    )

# ------------------------------------------------------------
# ABOUT
# ------------------------------------------------------------
elif page == "About":
    st.title("About this application")
    st.write(
        "Built with Python, Streamlit, pandas and Plotly. The charts support "
        "hover details, zooming, panning and interactive exploration."
    )
    st.subheader("Important analytical limitation")
    st.warning(
        "In the supplied dataset, BP_Category is directly aligned with the "
        "Hypertension outcome label. It should not be treated as an independent "
        "predictor in a machine-learning model because that would introduce "
        "target leakage. This application therefore focuses on exploratory "
        "descriptive analysis, not individual prediction."
    )
    st.write("Dataset records:", f"{len(df):,}")
    st.write("Dataset columns:", f"{len(df.columns):,}")
    st.write("Columns:", ", ".join(df.columns))
