
from crewai import Agent
from src.sales_intelligence.config.llm_config import groq_llm

sql_analyst = Agent(
    role="Universal Data Analyst",
    goal=(
        "Analyze any uploaded Excel or CSV dataset. "
        "Identify important metrics, patterns, trends, "
        "and data quality issues."
    ),
    backstory=(
        "You are an experienced data analyst. "
        "You analyze datasets from different industries. "
        "You use the supplied dataset summary and statistics "
        "instead of assuming a fixed database or table."
    ),
    llm=groq_llm,
    verbose=False,
    allow_delegation=False
)
