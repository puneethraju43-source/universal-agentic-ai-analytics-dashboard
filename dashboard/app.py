import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import hashlib
import html

import pandas as pd
import plotly.express as px
import streamlit as st

from src.sales_intelligence.data_pipeline.universal_processor import (
    process_dataset,
)
from src.sales_intelligence.data_pipeline.dataset_intelligence import (
    inspect_dataset,
)
from src.sales_intelligence.orchestration.crew import (
    run_universal_analysis,
)


# ============================================================
# 1. PAGE CONFIGURATION AND DESIGN
# ============================================================

st.set_page_config(
    page_title="Universal AI Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        [data-testid="stAppViewContainer"] {
            background: #f5f7fb;
        }

        [data-testid="stHeader"] {
            background: rgba(245, 247, 251, 0.92);
        }

        .block-container {
            max-width: 1450px;
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }

        [data-testid="stSidebar"] {
            background: #111827;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #e5e7eb;
        }

        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background: #1f2937;
            border: 1px dashed #64748b;
        }

        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 14px;
            padding: 15px 17px;
            box-shadow: 0 2px 9px rgba(15, 23, 42, 0.045);
        }

        [data-testid="stMetricLabel"] {
            color: #64748b;
            font-weight: 600;
        }

        [data-testid="stMetricValue"] {
            color: #111827;
            font-weight: 750;
        }

        .hero-card {
            background: linear-gradient(
                115deg,
                #111827 0%,
                #243b65 58%,
                #315b91 100%
            );
            border-radius: 18px;
            padding: 25px 28px;
            color: #ffffff;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(17, 24, 39, 0.12);
        }

        .hero-eyebrow {
            color: #bfdbfe;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 7px;
        }

        .hero-title {
            color: #ffffff;
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1.2;
            margin-bottom: 7px;
        }

        .hero-subtitle {
            color: #e5edf8;
            font-size: 0.96rem;
            margin-bottom: 0;
        }

        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 10px;
            font-weight: 650;
            min-height: 2.65rem;
        }

        div[data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 12px;
        }

        hr {
            border-color: #e5e7eb;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def parse_dates(series):
    """Parse date-like values across supported pandas versions."""

    try:
        parsed = pd.to_datetime(
            series,
            errors="coerce",
            format="mixed",
        )

        if parsed.notna().sum() == 0 and series.notna().sum() > 0:
            parsed = pd.to_datetime(
                series,
                errors="coerce",
            )

        return parsed

    except (TypeError, ValueError):

        return pd.to_datetime(
            series,
            errors="coerce",
        )


def build_chart_recommendations(
    numeric_columns,
    categorical_columns,
    date_columns,
):
    """Return chart recommendations based on detected column types."""

    recommendations = []

    if numeric_columns:
        recommendations.append(
            (
                "Histogram",
                "Explore the distribution of numeric values.",
            )
        )

    if numeric_columns and categorical_columns:
        recommendations.append(
            (
                "Bar chart",
                "Compare a numeric measure across categories.",
            )
        )

    if len(numeric_columns) >= 2:
        recommendations.append(
            (
                "Scatter chart",
                "Explore relationships between two numeric columns.",
            )
        )

    if categorical_columns:
        recommendations.append(
            (
                "Donut chart",
                "See how records are distributed across categories.",
            )
        )

    if numeric_columns and date_columns:
        recommendations.append(
            (
                "Line chart",
                "Explore how a numeric measure changes over time.",
            )
        )

    return recommendations


def make_quality_report(dataframe):
    """Build a column-level data quality table."""

    return pd.DataFrame(
        {
            "Column": dataframe.columns,
            "Data Type": dataframe.dtypes.astype(str).values,
            "Missing Values": dataframe.isnull().sum().values,
            "Missing Percentage": (
                dataframe.isnull().mean().values * 100
            ).round(2),
            "Unique Values": dataframe.nunique(dropna=True).values,
        }
    )


def build_trend_data(dataframe, date_column, numeric_column):
    """Prepare daily or monthly averages for a time-series chart."""

    dates = parse_dates(dataframe[date_column])

    values = pd.to_numeric(
        dataframe[numeric_column],
        errors="coerce",
    )

    trend = pd.DataFrame(
        {
            "date": dates,
            "value": values,
        }
    ).dropna()

    if trend.empty:
        return trend, "date"

    # Remove timezone information for consistent grouping.
    if getattr(trend["date"].dt, "tz", None) is not None:
        trend["date"] = trend["date"].dt.tz_localize(None)

    if trend["date"].nunique() > 90:

        trend["period"] = (
            trend["date"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        period_column = "period"

    else:

        trend["period"] = trend["date"].dt.floor("D")
        period_column = "period"

    trend = (
        trend.groupby(period_column, as_index=False)["value"]
        .mean()
        .sort_values(period_column)
    )

    return trend, period_column


def create_ai_summary(
    summary,
    dataframe,
    numeric_columns,
    categorical_columns,
    date_columns,
):
    """Prepare accurate information for the AI agents."""

    ai_summary = dict(summary)

    ai_summary.update(
        {
            "total_rows": len(dataframe),
            "total_columns": len(dataframe.columns),
            "missing_values": int(
                dataframe.isnull().sum().sum()
            ),
            "columns": dataframe.columns.tolist(),
            "data_types": dataframe.dtypes.astype(str).to_dict(),
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "datetime_columns": date_columns,
            "missing_by_column": dataframe.isnull().sum().to_dict(),
        }
    )

    return ai_summary


# ============================================================
# 3. SIDEBAR: UPLOAD AND NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("## 📊 Universal AI")

    st.caption("Analytics workspace")

    st.divider()

uploaded_files = st.file_uploader(
    "Upload your datasets",
    type=["xlsx", "xls", "csv"],
    accept_multiple_files=True,
    help="Upload multiple Excel or CSV files.",
)

if uploaded_files:
    selected_index = st.selectbox(
        "Select dataset to analyse",
        options=range(len(uploaded_files)),
        format_func=lambda i: uploaded_files[i].name,
        key="selected_dataset",
    )
    uploaded_file = uploaded_files[selected_index]
else:
    uploaded_file = None

    st.divider()

    st.caption("WORKSPACE")


if uploaded_file is None:

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">
                AI-powered business intelligence
            </div>

            <div class="hero-title">
                Universal AI Analytics Dashboard
            </div>

            <p class="hero-subtitle">
                Upload an Excel or CSV file to automatically
                understand your data, explore visualizations,
                review data quality and generate AI insights.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Upload an Excel or CSV dataset using the sidebar to get started."
    )

    st.markdown("**Your workspace includes**")

    welcome_columns = st.columns(4)

    welcome_items = [
        (
            "🧠",
            "Data understanding",
            "Detect numeric, category and date columns.",
        ),
        (
            "📈",
            "Visual analytics",
            "Create charts that adapt to your dataset.",
        ),
        (
            "🔍",
            "Data quality",
            "Review missing values and duplicate records.",
        ),
        (
            "🤖",
            "Agentic AI",
            "Generate insights and a final analysis report.",
        ),
    ]

    for column, item in zip(welcome_columns, welcome_items):

        with column:

            st.markdown(f"### {item[0]} {item[1]}")

            st.caption(item[2])

    st.stop()


# ============================================================
# 4. FILE PROCESSING
# ============================================================

# --------------------------------------------------------
# Secure uploaded-file validation
# --------------------------------------------------------

MAX_UPLOAD_SIZE_MB = 50

file_bytes = uploaded_file.getvalue()

file_size_mb = len(file_bytes) / (1024 * 1024)

if file_size_mb > MAX_UPLOAD_SIZE_MB:

    st.error(
        f"File too large! Maximum allowed size is "
        f"{MAX_UPLOAD_SIZE_MB} MB."
    )

    st.stop()


allowed_extensions = {"csv", "xlsx", "xls"}

file_extension = (
    uploaded_file.name.rsplit(".", 1)[-1].lower()
    if "." in uploaded_file.name
    else ""
)

if file_extension not in allowed_extensions:

    st.error("Unsupported file format.")

    st.stop()


upload_key = hashlib.sha256(file_bytes).hexdigest()


if st.session_state.get("current_upload_key") != upload_key:

    st.session_state.current_upload_key = upload_key

    st.session_state.ai_results = None

    st.session_state.ai_results_key = None


try:

    uploaded_file.seek(0)

    df, summary, duplicate_rows = process_dataset(
        uploaded_file
    )

except Exception as error:

    st.error(f"Unable to process this file: {error}")

    st.stop()


if df is None or df.empty:

    st.warning(
        "The uploaded dataset contains no records to analyse."
    )

    st.stop()
# ============================================================
# UNIVERSAL DATASET INTELLIGENCE
# ============================================================

dataset_intelligence = inspect_dataset(df)

# ============================================================
# 5. IDENTIFY DATA TYPES
# ============================================================

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()


categorical_columns = [
    column
    for column in summary.get("categorical_columns", [])
    if column in df.columns
]


date_candidates = [
    column
    for column in summary.get("datetime_columns", [])
    if column in df.columns
]


valid_date_columns = []

for column in date_candidates:

    if parse_dates(df[column]).notna().sum() >= 2:

        valid_date_columns.append(column)


# ============================================================
# 6. SIDEBAR: NAVIGATION AND FILTERS
# ============================================================

with st.sidebar:

    navigation = st.radio(
        "Navigate",
        [
            "Overview",
            "Data Quality",
            "Visualizations",
            "AI Insights",
            "Export",
        ],
        index=0,
        key="dashboard_navigation",
    )

    st.divider()

    st.caption("DATA FILTERS")

    st.caption(
        "Filters update the dashboard charts and AI analysis."
    )
    # UNIVERSAL DATASET INTELLIGENCE

    st.markdown("### 🧠 Dataset Intelligence")

    intelligence_col1, intelligence_col2 = st.columns(2)

    with intelligence_col1:
        st.metric(
            "Detected Dataset Domain",
            dataset_intelligence["dataset_domain"]
        )

    with intelligence_col2:
        st.metric(
            "Matched Domain Keywords",
            dataset_intelligence["classification_strength"]
        )

    st.markdown("#### Detected Business Column Roles")

    detected_roles = dataset_intelligence["detected_business_roles"]

    if detected_roles:
        for role, columns in detected_roles.items():
            st.write(f"**{role}:** {', '.join(columns)}")
    else:
        st.info("No standard business column roles detected.")

filtered_df = df.copy()


filterable_columns = [
    column
    for column in categorical_columns
    if df[column].nunique(dropna=False) <= 100
]


with st.sidebar:

    if filterable_columns:

        for column in filterable_columns[:4]:

            all_column_values = (
                df[column]
                .astype("string")
                .fillna("Missing")
            )

            available_values = sorted(
                all_column_values.unique().tolist()
            )

            selected_values = st.multiselect(
                column.replace("_", " ").title(),
                options=available_values,
                default=available_values,
                key=f"filter_{upload_key[:10]}_{column}",
            )

            current_filtered_values = (
                filtered_df[column]
                .astype("string")
                .fillna("Missing")
            )

            filtered_df = filtered_df.loc[
                current_filtered_values.isin(selected_values)
            ].copy()

    else:

        st.caption(
            "No low-cardinality category columns are available for filtering."
        )

    st.divider()

    st.caption(f"File: {uploaded_file.name}")

    st.caption(f"Processed records: {len(df):,}")


# ============================================================
# 7. GLOBAL PAGE HEADER
# ============================================================

file_display_name = html.escape(uploaded_file.name)

st.markdown(
    f"""
    <div class="hero-card">

        <div class="hero-eyebrow">
            AI-powered business intelligence
        </div>

        <div class="hero-title">
            Universal AI Analytics
        </div>

        <p class="hero-subtitle">
            Analysing <strong>{file_display_name}</strong> ·
            {len(df):,} cleaned records ·
            {len(df.columns):,} columns
        </p>

    </div>
    """,
    unsafe_allow_html=True,
)


if filtered_df.empty:

    st.warning(
        "No records match the selected sidebar filters. "
        "Adjust the filters to continue."
    )

    st.stop()


# ============================================================
# 8. FILTERED DATA INFORMATION
# ============================================================

filtered_numeric_columns = [
    column
    for column in numeric_columns
    if column in filtered_df.columns
]


filtered_categorical_columns = [
    column
    for column in categorical_columns
    if column in filtered_df.columns
]


filtered_date_columns = [
    column
    for column in valid_date_columns
    if column in filtered_df.columns
]


quality_report = make_quality_report(df)

missing_total = int(
    df.isnull().sum().sum()
)

duplicate_count = len(duplicate_rows)


# ============================================================
# 9. OVERVIEW PAGE
# ============================================================

if navigation == "Overview":

    st.subheader("📁 Dataset Overview")

    st.caption(
        "A quick summary of the uploaded and cleaned dataset."
    )

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Total Records",
        f"{len(df):,}",
    )

    metric_columns[1].metric(
        "Total Columns",
        f"{len(df.columns):,}",
    )

    metric_columns[2].metric(
        "Missing Values",
        f"{missing_total:,}",
    )

    metric_columns[3].metric(
        "Duplicates Removed",
        f"{duplicate_count:,}",
    )

    st.divider()

    st.subheader("🧠 Automatic Data Understanding")

    type_columns = st.columns(3)

    type_columns[0].metric(
        "Numeric Columns",
        len(numeric_columns),
    )

    type_columns[1].metric(
        "Categorical Columns",
        len(categorical_columns),
    )

    type_columns[2].metric(
        "Date / Time Columns",
        len(date_candidates),
    )

    with st.expander("View detected column names"):

        detected_columns = st.columns(3)

        with detected_columns[0]:

            st.markdown("**🔢 Numeric**")

            st.write(
                numeric_columns or "None detected"
            )

        with detected_columns[1]:

            st.markdown("**🏷️ Categorical**")

            st.write(
                categorical_columns or "None detected"
            )

        with detected_columns[2]:

            st.markdown("**📅 Date / Time**")

            st.write(
                date_candidates or "None detected"
            )

    st.divider()

    st.subheader("📋 Dataset Preview")

    st.caption(
        f"Showing the first {min(100, len(filtered_df)):,} filtered records."
    )

    st.dataframe(
        filtered_df.head(100),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("✨ Available Analytics")

    recommendations = build_chart_recommendations(
        filtered_numeric_columns,
        filtered_categorical_columns,
        filtered_date_columns,
    )

    if recommendations:

        recommendation_columns = st.columns(
            min(3, len(recommendations))
        )

        for index, (chart_name, description) in enumerate(
            recommendations
        ):

            with recommendation_columns[
                index % len(recommendation_columns)
            ]:

                st.markdown(f"**📊 {chart_name}**")

                st.caption(description)

    else:

        st.info(
            "This dataset does not currently contain enough "
            "suitable columns for automatic charts."
        )


# ============================================================
# 10. DATA QUALITY PAGE
# ============================================================

elif navigation == "Data Quality":

    st.subheader("🔍 Data Quality Report")

    st.caption(
        "Review missing values, column types, unique values "
        "and duplicate records."
    )

    quality_columns = st.columns(3)

    quality_columns[0].metric(
        "Missing Cells",
        f"{missing_total:,}",
    )

    quality_columns[1].metric(
        "Columns With Missing Data",
        int((df.isnull().sum() > 0).sum()),
    )

    quality_columns[2].metric(
        "Duplicate Rows Removed",
        f"{duplicate_count:,}",
    )

    st.markdown("#### Column-level quality")

    st.dataframe(
        quality_report,
        use_container_width=True,
        hide_index=True,
    )

    columns_with_missing = quality_report.loc[
        quality_report["Missing Values"] > 0
    ].sort_values(
        "Missing Values",
        ascending=False,
    )

    if not columns_with_missing.empty:

        st.markdown("#### Missing values by column")

        missing_chart = px.bar(
            columns_with_missing,
            x="Column",
            y="Missing Values",
            color="Missing Values",
            color_continuous_scale="Tealgrn",
            title="Missing Values by Column",
        )

        st.plotly_chart(
            missing_chart,
            use_container_width=True,
            key="quality_missing_chart",
        )

    else:

        st.success(
            "No missing values were found in the cleaned dataset."
        )

    st.divider()

    st.markdown("#### Duplicate records")

    if not duplicate_rows.empty:

        st.warning(
            f"Found {duplicate_count:,} exact duplicate rows. "
            "The extra occurrences were removed from the cleaned dataset."
        )

        with st.expander("View duplicate rows"):

            st.dataframe(
                duplicate_rows,
                use_container_width=True,
                hide_index=True,
            )

    else:

        st.success(
            "No exact duplicate rows were found."
        )

    st.caption(
        "Missing values are reported, not automatically filled. "
        "The source values are not changed by this report."
    )


# ============================================================
# 11. VISUALIZATIONS PAGE
# ============================================================

elif navigation == "Visualizations":

    st.subheader("📈 Interactive Data Visualizations")

    st.caption(
        "Charts are selected automatically from the available column types."
    )

    recommendations = build_chart_recommendations(
        filtered_numeric_columns,
        filtered_categorical_columns,
        filtered_date_columns,
    )

    if recommendations:

        st.markdown("#### Recommended charts")

        recommendation_columns = st.columns(
            min(3, len(recommendations))
        )

        for index, (chart_name, description) in enumerate(
            recommendations
        ):

            with recommendation_columns[
                index % len(recommendation_columns)
            ]:

                st.markdown(f"**{chart_name}**")

                st.caption(description)

    if (
        not filtered_numeric_columns
        and not filtered_categorical_columns
    ):

        st.info(
            "No suitable numeric or categorical columns "
            "were detected for charts."
        )

    # --------------------------------------------------------
    # HISTOGRAM
    # --------------------------------------------------------

    if filtered_numeric_columns:

        histogram_column = filtered_numeric_columns[0]

        histogram_chart = px.histogram(
            filtered_df,
            x=histogram_column,
            title=(
                f"Distribution of "
                f"{histogram_column.replace('_', ' ').title()}"
            ),
            color_discrete_sequence=["#6366F1"],
        )

        histogram_chart.update_layout(
            bargap=0.08,
            xaxis_title=histogram_column.replace("_", " ").title(),
            yaxis_title="Record Count",
        )

        st.plotly_chart(
            histogram_chart,
            use_container_width=True,
            key="visual_histogram_chart",
        )

    # --------------------------------------------------------
    # BAR CHART
    # --------------------------------------------------------

    if (
        filtered_numeric_columns
        and filtered_categorical_columns
    ):

        bar_category = filtered_categorical_columns[0]

        bar_metric = filtered_numeric_columns[0]

        bar_source = filtered_df[
            [bar_category, bar_metric]
        ].copy()

        bar_source[bar_category] = (
            bar_source[bar_category]
            .astype("string")
            .fillna("Missing")
            .astype(str)
        )

        bar_data = (
            bar_source
            .groupby(bar_category, as_index=False)[bar_metric]
            .mean()
            .sort_values(
                bar_metric,
                ascending=False,
            )
            .head(12)
        )

        bar_chart = px.bar(
            bar_data,
            x=bar_category,
            y=bar_metric,
            color=bar_category,
            title=(
                f"Average {bar_metric.replace('_', ' ').title()} "
                f"by {bar_category.replace('_', ' ').title()}"
            ),
            color_discrete_sequence=px.colors.qualitative.Bold,
        )

        bar_chart.update_layout(
            showlegend=False,
            xaxis_title=bar_category.replace("_", " ").title(),
            yaxis_title=f"Average {bar_metric.replace('_', ' ').title()}",
        )

        st.plotly_chart(
            bar_chart,
            use_container_width=True,
            key="visual_bar_chart",
        )

    # --------------------------------------------------------
    # SCATTER CHART
    # --------------------------------------------------------

    if len(filtered_numeric_columns) >= 2:

        scatter_x = filtered_numeric_columns[0]

        scatter_y = filtered_numeric_columns[1]

        scatter_source = filtered_df

        if len(scatter_source) > 5000:

            scatter_source = scatter_source.sample(
                5000,
                random_state=42,
            )

        scatter_chart = px.scatter(
            scatter_source,
            x=scatter_x,
            y=scatter_y,
            title=(
                f"{scatter_x.replace('_', ' ').title()} "
                f"vs {scatter_y.replace('_', ' ').title()}"
            ),
            color_discrete_sequence=["#06B6D4"],
            opacity=0.78,
        )

        st.plotly_chart(
            scatter_chart,
            use_container_width=True,
            key="visual_scatter_chart",
        )

    # --------------------------------------------------------
    # DONUT CHART
    # --------------------------------------------------------

    if filtered_categorical_columns:

        donut_column = filtered_categorical_columns[0]

        category_counts = (
            filtered_df[donut_column]
            .astype("string")
            .fillna("Missing")
            .astype(str)
            .value_counts()
        )

        if len(category_counts) > 8:

            top_categories = category_counts.iloc[:7].copy()

            other_count = category_counts.iloc[7:].sum()

            category_counts = pd.concat(
                [
                    top_categories,
                    pd.Series({"Other": other_count}),
                ]
            )

        donut_data = (
            category_counts
            .rename_axis("Category")
            .reset_index(name="Records")
        )

        donut_chart = px.pie(
            donut_data,
            names="Category",
            values="Records",
            hole=0.48,
            title=(
                f"Distribution by "
                f"{donut_column.replace('_', ' ').title()}"
            ),
            color_discrete_sequence=px.colors.qualitative.Bold,
        )

        st.plotly_chart(
            donut_chart,
            use_container_width=True,
            key="visual_donut_chart",
        )

    # --------------------------------------------------------
    # DATE-BASED TREND CHART
    # --------------------------------------------------------

    if (
        filtered_date_columns
        and filtered_numeric_columns
    ):

        trend_date_column = filtered_date_columns[0]

        trend_metric = filtered_numeric_columns[0]

        trend_data, trend_period_column = build_trend_data(
            filtered_df,
            trend_date_column,
            trend_metric,
        )

        if not trend_data.empty:

            trend_chart = px.line(
                trend_data,
                x=trend_period_column,
                y="value",
                markers=True,
                title=(
                    f"{trend_metric.replace('_', ' ').title()} "
                    "Over Time"
                ),
                color_discrete_sequence=["#10B981"],
            )

            trend_chart.update_layout(
                xaxis_title="Date",
                yaxis_title=trend_metric.replace("_", " ").title(),
            )

            st.plotly_chart(
                trend_chart,
                use_container_width=True,
                key="visual_trend_chart",
            )

        else:

            st.info(
                "No valid date and numeric values were "
                "available for a trend chart."
            )

    elif not filtered_date_columns:

        st.info(
            "A suitable date column was not detected. "
            "Time-based charts are hidden for this dataset."
        )


# ============================================================
# 12. AI INSIGHTS PAGE
# ============================================================

elif navigation == "AI Insights":

    st.subheader("🤖 Agentic AI Dataset Analysis")

    st.caption(
        "Four specialised agents analyse the current filtered "
        "dataset and prepare a final report."
    )

    agent_columns = st.columns(4)

    agent_descriptions = [
        (
            "01",
            "Data Analyst",
            "Analyses data, metrics and patterns.",
        ),
        (
            "02",
            "Business Analyst",
            "Interprets findings and trends.",
        ),
        (
            "03",
            "Decision Agent",
            "Creates evidence-based recommendations.",
        ),
        (
            "04",
            "Report Generator",
            "Prepares the final intelligence report.",
        ),
    ]

    for column, (
        number,
        role,
        description,
    ) in zip(
        agent_columns,
        agent_descriptions,
    ):

        with column:

            st.markdown(f"**{number} · {role}**")

            st.caption(description)

    analysis_csv = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    analysis_key = hashlib.sha256(
        upload_key.encode("utf-8") + analysis_csv
    ).hexdigest()

    st.info(
        f"The agents will analyse {len(filtered_df):,} filtered "
        f"records and {len(filtered_df.columns):,} columns. "
        "This workflow makes multiple Groq calls."
    )

    if st.button(
        "🚀 Generate AI Insights",
        type="primary",
        use_container_width=False,
        key="generate_ai_insights_button",
    ):

        try:

            ai_summary = create_ai_summary(
                summary,
                filtered_df,
                filtered_numeric_columns,
                filtered_categorical_columns,
                filtered_date_columns,
            )

            with st.spinner(
                "The four AI agents are analysing your dataset..."
            ):

                ai_results = run_universal_analysis(
                    filtered_df,
                    ai_summary,
                )

            st.session_state.ai_results = ai_results

            st.session_state.ai_results_key = analysis_key

            st.success(
                "AI analysis completed successfully!"
            )

        except Exception as error:

            st.session_state.ai_results = None

            st.session_state.ai_results_key = None

            st.error(
                f"AI analysis could not be completed: {error}"
            )

            st.caption(
                "A Groq rate limit or temporary model/API issue "
                "may interrupt the multi-agent workflow. "
                "Wait until the limit resets before trying again; "
                "avoid repeatedly clicking the button."
            )

    saved_results = st.session_state.get(
        "ai_results"
    )

    saved_results_key = st.session_state.get(
        "ai_results_key"
    )

    if (
        saved_results
        and saved_results_key == analysis_key
    ):

        st.divider()

        st.success(
            "AI results are ready for the current dataset and filters."
        )

        with st.expander(
            "📊 Data Analyst Findings",
            expanded=True,
        ):

            st.write(
                saved_results.get(
                    "analysis",
                    "No data analysis was returned.",
                )
            )

        with st.expander(
            "💡 Business Intelligence Insights"
        ):

            st.write(
                saved_results.get(
                    "business_insights",
                    "No business insights were returned.",
                )
            )

        with st.expander(
            "🎯 AI Recommendations"
        ):

            st.write(
                saved_results.get(
                    "recommendations",
                    "No recommendations were returned.",
                )
            )

        st.markdown(
            "#### 📄 Final AI Intelligence Report"
        )

        st.markdown(
            saved_results.get(
                "final_report",
                "No final report was returned.",
            )
        )

    elif saved_results:

        st.info(
            "The filters have changed since the last AI analysis. "
            "Generate new insights to analyse the current filtered records."
        )

    else:

        st.info(
            "Select Generate AI Insights to start the four-agent analysis."
        )


# ============================================================
# 13. EXPORT PAGE
# ============================================================

elif navigation == "Export":

    st.subheader("⬇️ Export Your Data")

    st.caption(
        "Download the cleaned dataset or the currently filtered records."
    )

    export_columns = st.columns(2)

    with export_columns[0]:

        st.markdown("**Complete cleaned dataset**")

        st.caption(
            "All rows after exact duplicate removal."
        )

        full_csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Full Cleaned CSV",
            data=full_csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            key="download_full_cleaned_csv",
            use_container_width=True,
        )

    with export_columns[1]:

        st.markdown("**Filtered dataset**")

        st.caption(
            "Only the records matching your sidebar filters."
        )

        filtered_csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Filtered CSV",
            data=filtered_csv,
            file_name="filtered_dataset.csv",
            mime="text/csv",
            key="download_filtered_csv",
            use_container_width=True,
        )

    if not duplicate_rows.empty:

        st.divider()

        st.markdown("**Duplicate records report**")

        duplicate_csv = duplicate_rows.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Duplicate Rows CSV",
            data=duplicate_csv,
            file_name="duplicate_records.csv",
            mime="text/csv",
            key="download_duplicate_rows_csv",
        )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "Universal AI Analytics Dashboard · "
    "Automated data understanding · "
    "Interactive visualizations · "
    "Four-agent AI analysis"
)
