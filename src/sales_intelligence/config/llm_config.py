
import os
from pathlib import Path
from dotenv import load_dotenv
from crewai import LLM

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env", override=True)

groq_llm = LLM(
    model=os.getenv("GROQ_MODEL", "groq/llama-3.3-70b-versatile"),
    api_key=os.getenv("GROQ_API_KEY")
)
