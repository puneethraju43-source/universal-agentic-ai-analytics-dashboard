
from crewai import Crew, Process, Task

from src.sales_intelligence.tasks.sales_tasks import (
    sql_analysis_task,
    business_analysis_task,
    decision_task,
    report_task
)


def build_dataset_context(df, summary):
    """Create a compact dataset profile for the first agent."""

    lines = [
        "DATASET OVERVIEW",
        f"File: {summary.get('file_name', 'Uploaded dataset')}",
        f"Rows: {len(df)}",
        f"Columns: {len(df.columns)}",
        f"Missing values: {int(df.isnull().sum().sum())}",
        f"Duplicates removed: {summary.get('duplicates_removed', 0)}",
        "",
        "COLUMN TYPES:",
        df.dtypes.astype(str).to_string(),
    ]

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:
        lines.extend([
            "",
            "NUMERIC STATISTICS:",
            numeric_df.iloc[:, :8].describe().round(2).to_string()
        ])

    lines.extend(["", "SAMPLE RECORDS:", df.head(3).iloc[:, :10].to_string(index=False)])

    for column in summary.get("categorical_columns", [])[:5]:
        if column in df.columns:
            counts = (
                df[column]
                .astype("string")
                .fillna("Missing")
                .value_counts()
                .head(3)
            )
            lines.append(
                f"Top values in {column}: {counts.to_dict()}"
            )

    return "\n".join(lines)


def run_universal_analysis(df, summary):

    dataset_context = build_dataset_context(df, summary)

    workflow = [
        ("Data Analysis", sql_analysis_task),
        ("Business Analysis", business_analysis_task),
        ("AI Recommendations", decision_task),
        ("Final Report", report_task)
    ]

    previous_results = {}

    for index, (task_name, original_task) in enumerate(workflow):

        # Send full dataset information only to the first agent.
        if index == 0:
            additional_context = (
                "\n\nUPLOADED DATASET INFORMATION:\n"
                + dataset_context
            )

        else:
            # Limit previous findings before handing them forward.
            previous_context = "\n\n".join(
                f"{name}:\n{str(result)[:1600]}"
                for name, result in previous_results.items()
            )

            additional_context = (
                "\n\nPREVIOUS AGENT FINDINGS:\n"
                + previous_context
            )

        current_task = Task(
            description=(
                original_task.description
                + additional_context
            ),
            expected_output=original_task.expected_output,
            agent=original_task.agent
        )

        crew = Crew(
            agents=[original_task.agent],
            tasks=[current_task],
            process=Process.sequential,
            verbose=False
        )

        result = crew.kickoff()

        previous_results[task_name] = str(result)

    return {
        "analysis": previous_results["Data Analysis"],
        "business_insights": previous_results["Business Analysis"],
        "recommendations": previous_results["AI Recommendations"],
        "final_report": previous_results["Final Report"]
    }

