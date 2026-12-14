
from crewai import Agent
from src.sales_intelligence.config.llm_config import groq_llm

report_generator = Agent(
    role="Universal Data Intelligence Report Specialist",
    goal=(
        "Generate professional analytical reports for any "
        "uploaded dataset, including key findings, trends, "
        "data quality observations and recommendations."
    ),
    backstory=(
        "You are a professional data reporting specialist. "
        "You transform analytical findings from different "
        "industries into clear, structured and useful reports "
        "for decision-makers."
    ),
    llm=groq_llm,
    verbose=False,
    allow_delegation=False
)
