
from crewai import Task

from src.sales_intelligence.agents.sql_analyst import sql_analyst
from src.sales_intelligence.agents.business_analyst import business_analyst
from src.sales_intelligence.agents.decision_agent import decision_agent
from src.sales_intelligence.agents.report_generator import report_generator


# Task 1: Universal Data Analysis
sql_analysis_task = Task(
    description=(
        "Analyze the uploaded dataset using the dataset summary, "
        "column information, data types, statistics and sample rows "
        "provided in the task input. Identify important metrics, "
        "patterns, missing values, unusual values and relationships. "
        "Do not assume a sales dataset or fixed column names. "
        "Use only the information provided."
    ),
    expected_output=(
        "A structured dataset analysis with key metrics, "
        "data quality observations and important patterns."
    ),
    agent=sql_analyst
)


# Task 2: Business Intelligence Analysis
business_analysis_task = Task(
    description=(
        "Interpret the dataset analysis. Identify meaningful trends, "
        "relationships, unusual patterns and possible opportunities. "
        "Adapt your analysis to the dataset's actual domain."
    ),
    expected_output=(
        "A structured business intelligence analysis "
        "with evidence-based findings."
    ),
    agent=business_analyst,
    context=[sql_analysis_task]
)


# Task 3: AI Recommendations
decision_task = Task(
    description=(
        "Evaluate the analysis and provide practical recommendations. "
        "Identify potential risks, improvement areas and opportunities. "
        "Support each recommendation with evidence from the dataset. "
        "Do not invent facts."
    ),
    expected_output=(
        "Prioritized recommendations with reasons and expected benefits."
    ),
    agent=decision_agent,
    context=[business_analysis_task]
)


# Task 4: Final AI Report
report_task = Task(
    description=(
        "Create a professional analytical report for the uploaded dataset. "
        "Include dataset overview, important metrics, key findings, "
        "trends, data quality observations, potential risks and "
        "practical recommendations. Adapt the report to the dataset. "
        "Do not include metrics that are not available. "
        "Keep the report under 500 words."
    ),
    expected_output=(
        "A concise, professional dataset intelligence report "
        "with findings, risks and recommendations. Maximum 500 words."
    ),
    agent=report_generator,
    context=[sql_analysis_task, business_analysis_task, decision_task]
)
