
from crewai import Crew, Process, Task

from src.sales_intelligence.tasks.sales_tasks import (
    sql_analysis_task,
    business_analysis_task,
    decision_task,
    report_task
)


def run_universal_analysis(df, summary):

    # Prepare dataset information for AI agents
    dataset_context = f"""
    DATASET OVERVIEW:
    File: {summary['file_name']}
    Total Records: {len(df)}
    Total Columns: {len(df.columns)}
    Missing Values: {int(df.isnull().sum().sum())}
    Duplicates Removed: {summary['duplicates_removed']}

    COLUMNS:
    {df.dtypes.to_string()}

    DATA STATISTICS:
    {df.describe(include='all').to_string()}

    SAMPLE DATA:
    {df.head(5).to_string(index=False)}
    """

    workflow = [
        ("Data Analysis", sql_analysis_task),
        ("Business Analysis", business_analysis_task),
        ("AI Recommendations", decision_task),
        ("Final Report", report_task)
    ]

    previous_results = {}
    final_report = ""

    for task_name, original_task in workflow:

        previous_context = "\n".join(
            f"{name}:\n{result}"
            for name, result in previous_results.items()
        )

        task_description = (
            original_task.description
            + "\n\nUPLOADED DATASET INFORMATION:\n"
            + dataset_context
            + "\n\nPREVIOUS AGENT FINDINGS:\n"
            + previous_context
        )

        current_task = Task(
            description=task_description,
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

        if task_name == "Final Report":
            final_report = str(result)

    return {
        "analysis": previous_results["Data Analysis"],
        "business_insights": previous_results["Business Analysis"],
        "recommendations": previous_results["AI Recommendations"],
        "final_report": final_report
    }
