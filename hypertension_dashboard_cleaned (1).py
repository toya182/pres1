from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

try:
    import statsmodels  # needed for the scatter trendline
    HAS_SM = True
except ImportError:
    HAS_SM = False

st.set_page_config(page_title="Hypertension Risk Analytics", page_icon="📊", layout="wide")

# --- Theme inspired by the supplied Adult Census dashboard reference ---
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background:#171513; color:#eeeae6; }
[data-testid="stSidebar"] { background:#24221f; border-right:1px solid #393632; }
.block-container { padding-top:1.6rem; padding-bottom:2rem; max-width:1500px; }
h1,h2,h3 { color:#f4f1ed !important; letter-spacing:-.02em; }
p, label, .stMarkdown { color:#d0cbc5; }
div[data-testid="stMetric"] { background:#201e1b; border:1px solid #393530; padding:14px 16px; border-radius:12px; }
div[data-testid="stMetricLabel"] { color:#bcb5ad; }
div[data-testid="stMetricValue"] { color:#f5f2ee; }
.stTabs [data-baseweb="tab-list"] { gap:18px; border-bottom:1px solid #45403a; }
.stTabs [data-baseweb="tab"] { color:#c9c2ba; padding:12px 8px; }
.stTabs [aria-selected="true"] { color:#f05b78 !important; border-bottom:3px solid #d94b68 !important; }
.stSelectbox div, .stMultiSelect div, .stTextInput input { border-radius:9px; }
hr { border-color:#45403a; }
.small-muted { color:#aaa39b; font-size:.92rem; }
</style>
""", unsafe_allow_html=True)

EXPECTED = "hypertension_dataset_5000 (1).csv"
NUMERIC = ["Age","BMI","Waist_Circumference_cm","Sleep_Hours","Creatinine_mg_dL",
           "Fasting_Glucose_mg_dL","Cholesterol_mg_dL","Systolic_BP_mmHg","Diastolic_BP_mmHg"]
CATEGORICAL = ["Gender","Salt_Intake","Physical_Activity","Alcohol_Consumption",
               "Smoking_Status","Stress_Level","Family_History_HTN","BP_Category","Hypertension"]

def load_data():
    path = Path(__file__).with_name(EXPECTED)
    if path.exists():
        return pd.read_csv(path), EXPECTED
    return None, None

def clean_data(raw, cat_method, num_method, remove_dupes, outlier_method):
    data = raw.copy()
    duplicates = int(data.duplicated().sum())
    if remove_dupes:
        data = data.drop_duplicates()
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]):
            fill = data[col].median() if num_method == "Median" else data[col].mean()
            data[col] = data[col].fillna(fill)
            if outlier_method == "Cap at 1.5×IQR" and data[col].notna().any():
                q1, q3 = data[col].quantile([.25,.75])
                iqr = q3-q1
                data[col] = data[col].clip(q1-1.5*iqr, q3+1.5*iqr)
        else:
            mode = data[col].mode(dropna=True)
            if cat_method == "Mode" and not mode.empty:
                data[col] = data[col].fillna(mode.iloc[0])
            elif cat_method == "Label as missing":
                data[col] = data[col].fillna("Missing")
    return data, duplicates

raw, source_name = load_data()
if raw is None:
    st.title("📊 Hypertension Risk Analytics Dashboard")
    st.error(f"Dataset not found. Please place **{EXPECTED}** in the same folder as this Python file.")
    st.stop()

raw_missing = int(raw.isna().sum().sum())
raw_duplicates = int(raw.duplicated().sum())

with st.sidebar:
    st.markdown("## ⚙️ Dashboard settings")
    st.caption(f"Source: {source_name}")
    st.markdown("---")
    st.markdown("### Preprocessing options")
    cat_method = st.selectbox("Categorical missing values", ["Mode","Label as missing"])
    num_method = st.selectbox("Numeric missing values", ["Median","Mean"])
    remove_dupes = st.checkbox("Remove duplicate rows", value=True)
    outlier_method = st.selectbox("Numeric outlier treatment", ["Keep original values","Cap at 1.5×IQR"])
    st.markdown("---")
    st.markdown("### Explore / filter data")

cleaned, duplicate_count = clean_data(raw, cat_method, num_method, remove_dupes, outlier_method)
filtered = cleaned.copy()

with st.sidebar:
    # Filters apply consistently to every tab.
    if "Hypertension" in filtered:
        opts = sorted(filtered["Hypertension"].dropna().astype(str).unique())
        selected = st.multiselect("Hypertension outcome", opts, default=opts, key="filter_Hypertension")
        if selected: filtered = filtered[filtered["Hypertension"].astype(str).isin(selected)]
    for col, label in [("Gender","Gender"),("Salt_Intake","Salt intake"),
                       ("Physical_Activity","Physical activity"),
                       ("Family_History_HTN","Family history")]:
        if col in filtered.columns:
            opts = sorted(filtered[col].dropna().astype(str).unique())
            chosen = st.multiselect(label, opts, default=opts, key=f"filter_{col}")
            if chosen: filtered = filtered[filtered[col].astype(str).isin(chosen)]
    if "Age" in filtered:
        amin, amax = int(np.floor(cleaned["Age"].min())), int(np.ceil(cleaned["Age"].max()))
        age_range = st.slider("Age range", amin, amax, (amin, amax), key="filter_Age")
        filtered = filtered[filtered["Age"].between(age_range[0], age_range[1])]
    if st.button("↺ Reset filters", width="stretch"):
        for key in ["filter_Hypertension","filter_Age","filter_Gender","filter_Salt_Intake","filter_Physical_Activity","filter_Family_History_HTN"]:
            st.session_state.pop(key, None)
        st.rerun()

st.title("📊 Hypertension Risk — Interactive Analytics Dashboard")
st.markdown("<p class='small-muted'>Explore demographic, lifestyle and clinical factors associated with hypertension. This dashboard is descriptive and does not establish causation or provide a diagnosis.</p>", unsafe_allow_html=True)

n_clean = len(cleaned)
n_filtered = len(filtered)
missing_after = int(cleaned.isna().sum().sum())
prevalence = (cleaned["Hypertension"].astype(str).eq("Yes").mean()*100) if "Hypertension" in cleaned else np.nan
m1,m2,m3,m4,m5 = st.columns(5)
m1.metric("Original records", f"{len(raw):,}")
m2.metric("Cleaned records", f"{n_clean:,}", delta=f"{n_clean-len(raw):,} rows")
m3.metric("Missing values", f"{raw_missing:,}", delta=f"{missing_after-raw_missing:+,} after cleaning")
m4.metric("Duplicate rows", f"{raw_duplicates:,}")
m5.metric("Hypertension", f"{prevalence:.1f}%" if pd.notna(prevalence) else "N/A")
st.markdown("---")
st.caption(f"Showing **{n_filtered:,}** of **{n_clean:,}** cleaned records after sidebar filters.")

overview, explore, compare, insights, quality, dataset = st.tabs([
    "📌 Overview", "🔎 Exploratory analysis", "📊 Categorical & numerical comparisons", "💡 Risk insights", "🧹 Data quality", "📄 Dataset"
])

PLOT = dict(template="plotly_dark", paper_bgcolor="#171513", plot_bgcolor="#171513",
            font=dict(color="#e9e4de"), margin=dict(l=20,r=20,t=55,b=20))
ACCENT = ["#80c7ff","#d94b68","#a78bfa","#f4b860","#65c9a7","#ed8a5a"]

with overview:
    st.subheader("Hypertension distribution")
    c1,c2 = st.columns([1.05,1.5])
    with c1:
        if "Hypertension" in filtered:
            counts = filtered["Hypertension"].astype(str).value_counts().rename_axis("Outcome").reset_index(name="People")
            fig = px.pie(counts, names="Outcome", values="People", hole=.58,
                         color="Outcome", color_discrete_map={"Yes":"#d94b68","No":"#80c7ff"},
                         title="Share of people by hypertension outcome")
            fig.update_traces(textposition="inside", textinfo="label+percent")
            fig.update_layout(**PLOT, legend_title_text="")
            st.plotly_chart(fig, key="chart_1", width="stretch")
    with c2:
        if "BP_Category" in filtered:
            counts = filtered["BP_Category"].astype(str).value_counts().rename_axis("BP category").reset_index(name="People")
            fig = px.bar(counts, x="BP category", y="People", color="BP category",
                         color_discrete_sequence=ACCENT, title="Blood pressure category")
            fig.update_layout(**PLOT, showlegend=False, xaxis_title="", yaxis_title="Number of records")
            st.plotly_chart(fig, key="chart_2", width="stretch")
    st.subheader("Dataset snapshot")
    snap = pd.DataFrame({"Measure":["Rows after cleaning","Columns","People with hypertension","People without hypertension"],
                         "Value":[f"{len(cleaned):,}",str(cleaned.shape[1]),
                                  f"{int(cleaned['Hypertension'].astype(str).eq('Yes').sum()):,}" if "Hypertension" in cleaned else "N/A",
                                  f"{int(cleaned['Hypertension'].astype(str).eq('No').sum()):,}" if "Hypertension" in cleaned else "N/A"]})
    st.dataframe(snap, width="stretch", hide_index=True)
    st.caption("Use the sidebar filters to explore a selected group. The figures and tables in each tab update based on the selected records.")

with explore:
    st.subheader("Interactive distribution explorer")
    numeric_cols = filtered.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        a,b,c = st.columns([1.5,1,1])
        with a: measure = st.selectbox("Choose a numerical measure", numeric_cols, index=numeric_cols.index("Age") if "Age" in numeric_cols else 0)
        with b: bins = st.slider("Histogram bins", 5, 60, 25)
        with c: chart_style = st.selectbox("Display style", ["Histogram","Histogram + box plot","Violin plot"])
        hue_options = ["None"] + (["Hypertension"] if "Hypertension" in filtered else [])
        hue = st.selectbox("Compare distributions by", hue_options)
        color_arg = "Hypertension" if hue != "None" else None
        if chart_style == "Violin plot":
            fig = px.violin(filtered, x=color_arg, y=measure, color=color_arg,
                            color_discrete_map={"Yes":"#d94b68","No":"#80c7ff"},
                            box=True, points="outliers", title=f"{measure} distribution")
        else:
            fig = px.histogram(filtered, x=measure, color=color_arg, nbins=bins,
                               barmode="overlay" if color_arg else "relative", opacity=.78,
                               color_discrete_map={"Yes":"#d94b68","No":"#80c7ff"},
                               marginal="box" if chart_style == "Histogram + box plot" else None,
                               title=f"Distribution of {measure}")
        fig.update_layout(**PLOT, xaxis_title=measure, yaxis_title="Number of records")
        if chart_style != "Violin plot":
            fig.update_traces(hovertemplate=f"{measure}: %{{x}}<br>Count: %{{y}}<extra></extra>")
        st.plotly_chart(fig, key="chart_3", width="stretch", config={"scrollZoom":True,"displaylogo":False})
        st.markdown("#### Compare clinical measurements")
        clinical = [c for c in ["Systolic_BP_mmHg","Diastolic_BP_mmHg","BMI","Cholesterol_mg_dL"] if c in filtered]
        if clinical:
            chosen_clinical = st.multiselect("Select measures for comparison", clinical, default=clinical[:2])
            if chosen_clinical:
                long = filtered[chosen_clinical].melt(var_name="Measure", value_name="Value")
                fig = px.box(long, x="Measure", y="Value", color="Measure", points="outliers",
                             color_discrete_sequence=ACCENT, title="Clinical measure comparison")
                fig.update_layout(**PLOT, showlegend=False)
                st.plotly_chart(fig, key="chart_4", width="stretch", config={"scrollZoom":True,"displaylogo":False})
    else:
        st.info("No numeric measures are available in the filtered data.")


with compare:
    st.subheader("Compare every categorical and numerical variable")
    st.caption("The variable lists are detected automatically from the dataset. All charts respond to the sidebar filters and preprocessing settings.")
    categorical_cols = filtered.select_dtypes(exclude=np.number).columns.tolist()
    numerical_cols = filtered.select_dtypes(include=np.number).columns.tolist()

    st.markdown("### Categorical variables")
    if categorical_cols:
        cat_choice = st.selectbox("Choose a categorical variable", categorical_cols, key="compare_cat_choice")
        cat_counts = (filtered[cat_choice].astype("string").fillna("Missing")
                      .value_counts().rename_axis("Category").reset_index(name="Records"))
        cat_left, cat_right = st.columns(2)
        with cat_left:
            fig = px.bar(cat_counts, x="Category", y="Records", color="Category",
                         color_discrete_sequence=ACCENT, title=f"Frequency of {cat_choice}")
            fig.update_layout(**PLOT, showlegend=False, xaxis_title=cat_choice, yaxis_title="Records")
            st.plotly_chart(fig, key="chart_5", width="stretch")
        with cat_right:
            fig = px.pie(cat_counts, names="Category", values="Records", hole=.5,
                         color_discrete_sequence=ACCENT, title=f"Proportion of {cat_choice}")
            fig.update_layout(**PLOT)
            st.plotly_chart(fig, key="chart_6", width="stretch")
        if "Hypertension" in filtered.columns and cat_choice != "Hypertension":
            st.markdown(f"#### {cat_choice} compared with hypertension")
            cross = pd.crosstab(filtered[cat_choice].astype("string").fillna("Missing"),
                                filtered["Hypertension"].astype("string").fillna("Missing"), normalize="index") * 100
            cross = cross.reset_index().melt(id_vars=cat_choice, var_name="Hypertension", value_name="Percentage")
            fig = px.bar(cross, x=cat_choice, y="Percentage", color="Hypertension", barmode="stack",
                         color_discrete_map={"Yes":"#d94b68", "No":"#80c7ff"},
                         title=f"Hypertension outcome within each {cat_choice} group")
            fig.update_layout(**PLOT, xaxis_title=cat_choice, yaxis_title="Within-group percentage (%)")
            st.plotly_chart(fig, key="chart_7", width="stretch")
        with st.expander("Show frequency tables for every categorical variable"):
            for col in categorical_cols:
                st.markdown(f"**{col}**")
                table = (filtered[col].astype("string").fillna("Missing").value_counts()
                         .rename_axis("Category").reset_index(name="Records"))
                table["Percentage (%)"] = (table["Records"] / max(len(filtered), 1) * 100).round(1)
                st.dataframe(table, width="stretch", hide_index=True)
    else:
        st.info("No categorical columns were detected.")

    st.markdown("---")
    st.markdown("### Numerical variables")
    if numerical_cols:
        num_choice = st.selectbox("Choose a numerical variable", numerical_cols, key="compare_num_choice")
        nleft, nright = st.columns(2)
        with nleft:
            st.markdown(f"**{num_choice} summary**")
            st.metric(f"Mean {num_choice}", f"{filtered[num_choice].mean():.2f}")
            st.metric(f"Median {num_choice}", f"{filtered[num_choice].median():.2f}")
        with nright:
            if "Hypertension" in filtered.columns:
                fig = px.box(filtered, x="Hypertension", y=num_choice, color="Hypertension",
                             color_discrete_map={"Yes":"#d94b68", "No":"#80c7ff"}, points="outliers",
                             title=f"{num_choice} by hypertension outcome")
                fig.update_layout(**PLOT, xaxis_title="Hypertension", yaxis_title=num_choice, showlegend=False)
                st.plotly_chart(fig, key="chart_8", width="stretch")
            else:
                st.metric(f"Mean {num_choice}", f"{filtered[num_choice].mean():.2f}")
                st.metric(f"Median {num_choice}", f"{filtered[num_choice].median():.2f}")
        st.markdown("#### Compare numerical variables")
        selected_nums = st.multiselect("Select numerical columns for side-by-side box plots", numerical_cols,
                                       default=numerical_cols, key="compare_multi_nums")
        if selected_nums:
            long_nums = filtered[selected_nums].melt(var_name="Measure", value_name="Value")
            fig = px.box(long_nums, x="Measure", y="Value", color="Measure", points="outliers",
                         color_discrete_sequence=ACCENT, title="All selected numerical variables — box plot comparison")
            fig.update_layout(**PLOT, showlegend=False, xaxis_title="Numerical variable", yaxis_title="Value")
            st.plotly_chart(fig, key="chart_9", width="stretch")
        st.markdown("#### Numerical summary for every numerical variable")
        st.dataframe(filtered[numerical_cols].describe().T.round(2), width="stretch")
        if len(numerical_cols) > 1:
            st.markdown("#### Correlation between numerical variables")
            corr = filtered[numerical_cols].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Numerical correlation matrix")
            fig.update_layout(**PLOT)
            st.plotly_chart(fig, key="chart_10", width="stretch")
            st.caption("Correlation describes linear association; it does not establish causation.")
            st.markdown("#### Compare any two numerical variables")
            sx, sy = st.columns(2)
            with sx:
                xvar = st.selectbox("X-axis variable", numerical_cols, index=0, key="compare_scatter_x")
            with sy:
                y_options = [c for c in numerical_cols if c != xvar]
                yvar = st.selectbox("Y-axis variable", y_options, index=0, key="compare_scatter_y")
            fig = px.scatter(filtered, x=xvar, y=yvar,
                             color="Hypertension" if "Hypertension" in filtered else None,
                             color_discrete_map={"Yes":"#d94b68", "No":"#80c7ff"},
                             opacity=.65, trendline="ols" if (HAS_SM and len(filtered) > 2) else None,
                             title=f"{yvar} compared with {xvar}")
            fig.update_layout(**PLOT)
            st.plotly_chart(fig, key="chart_11", width="stretch")
    else:
        st.info("No numerical columns were detected.")

with insights:
    st.subheader("Lifestyle and clinical patterns")
    candidates = [c for c in filtered.select_dtypes(exclude=np.number).columns if c != "Hypertension" and filtered[c].nunique(dropna=True) <= 30]
    if candidates and "Hypertension" in filtered:
        factor = st.selectbox("Explore factor", candidates)
        rate = filtered.groupby(factor, dropna=False)["Hypertension"].apply(lambda s: s.astype(str).eq("Yes").mean()*100).reset_index(name="Hypertension rate (%)")
        rate[factor] = rate[factor].astype(str)
        fig = px.bar(rate, x=factor, y="Hypertension rate (%)", color=factor,
                     color_discrete_sequence=ACCENT, title=f"Hypertension proportion by {factor.replace('_',' ')}")
        fig.update_layout(**PLOT, showlegend=False, xaxis_title="", yaxis_title="Hypertension (%)")
        st.plotly_chart(fig, key="chart_12", width="stretch")
        st.caption("These are descriptive proportions in the selected records; they do not demonstrate that a factor causes hypertension.")
    c1,c2 = st.columns(2)
    for col, slot in [("Age",c1),("BMI",c2)]:
        if col in filtered and "Hypertension" in filtered:
            with slot:
                fig = px.histogram(filtered, x=col, color="Hypertension", nbins=22, barmode="overlay",
                                   opacity=.75, color_discrete_map={"Yes":"#d94b68","No":"#80c7ff"},
                                   title=f"{col} by hypertension outcome")
                fig.update_layout(**PLOT)
                st.plotly_chart(fig, key="chart_13", width="stretch")

with quality:
    st.subheader("Data quality overview")
    q1,q2,q3 = st.columns(3)
    q1.metric("Missing values before cleaning", f"{raw_missing:,}")
    q2.metric("Duplicate rows detected", f"{duplicate_count:,}")
    q3.metric("Missing values after cleaning", f"{missing_after:,}")
    miss = raw.isna().sum().reset_index()
    miss.columns = ["Column","Missing values"]
    miss = miss[miss["Missing values"]>0].sort_values("Missing values",ascending=False)
    if not miss.empty:
        fig = px.bar(miss, x="Missing values", y="Column", orientation="h",
                     color="Missing values", color_continuous_scale=["#80c7ff","#d94b68"],
                     title="Missing values by column")
        fig.update_layout(**PLOT, yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, key="chart_14", width="stretch")
    else:
        st.success("No missing values were detected in the source dataset.")
    st.markdown("#### Numerical summary")
    nums = cleaned.select_dtypes(include=np.number)
    st.dataframe(nums.describe().T.round(2), width="stretch")

with dataset:
    st.subheader("Cleaned dataset explorer")
    search = st.text_input("Search rows (all visible columns)", placeholder="Type a value to search...")
    view = filtered.copy()
    if search:
        mask = view.astype(str).apply(lambda s: s.str.contains(search,case=False,na=False)).any(axis=1)
        view = view[mask]
    cols = st.multiselect("Columns to display", list(view.columns), default=list(view.columns))
    page_size = st.selectbox("Rows per page", [10,25,50,100], index=1)
    pages = max(1, int(np.ceil(len(view)/page_size)))
    page = st.number_input("Page", min_value=1, max_value=pages, value=1, step=1)
    st.caption(f"{len(view):,} matching records")
    st.dataframe(view[cols].iloc[(page-1)*page_size:page*page_size], width="stretch", hide_index=True)
    st.download_button("⬇️ Download filtered CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name="hypertension_filtered_data.csv", mime="text/csv")

st.markdown("---")
st.caption("Hypertension Risk Analytics • Exploratory educational tool • Not a medical diagnostic system")
