# 🚀 Universal Agentic AI Analytics Dashboard

An AI-powered multi-agent analytics platform that transforms uploaded datasets into meaningful business insights, interactive visualizations, intelligent recommendations, and analytical reports.

## 🌐 Live Demo

**Try the application:**  
https://universal-agentic-ai-analytics-dashboard-cpdk63anpc8an3yzxhzcd.streamlit.app/

## 📌 Project Overview

The Universal Agentic AI Analytics Dashboard is designed to simplify data analysis using Agentic AI.

Users can upload their own datasets and explore data through an interactive dashboard. Multiple AI agents collaborate to analyze the data, understand business performance, generate insights, and provide recommendations.

The goal is to make data analytics more accessible, intelligent, and efficient.

## ✨ Key Features

- Upload datasets for analysis.
- Support for Excel and CSV files.
- Dataset validation and preprocessing.
- Interactive data visualizations.
- Business performance analysis.
- AI-powered business insights.
- Intelligent decision recommendations.
- Automated analytical reports.

## 🤖 Multi-Agent Architecture

The project uses CrewAI to coordinate four specialized AI agents.

### 1. SQL Analyst
Analyzes dataset information and identifies important analytical patterns.

### 2. Business Analyst
Interprets analytical findings and evaluates business performance.

### 3. Decision Agent
Generates actionable recommendations based on analytical results.

### 4. Report Generator
Creates structured reports summarizing insights and recommendations.

## 🔄 Agent Workflow

1. User uploads a dataset.
2. The data pipeline validates and processes the dataset.
3. The SQL Analyst examines the available data.
4. The Business Analyst interprets the findings.
5. The Decision Agent generates recommendations.
6. The Report Generator prepares the final report.
7. Results are presented through the Streamlit dashboard.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| CrewAI | Multi-agent orchestration |
| Groq | Large Language Model |
| Streamlit | Interactive dashboard |
| Pandas | Data processing and analysis |
| Plotly | Interactive visualizations |
| Git & GitHub | Version control and source code hosting |
| Streamlit Cloud | Application deployment |

## 📂 Project Structure

```text
AGENTIC-SALES-INTELLIGENCE/
│
├── dashboard/
│   └── app.py
│
├── src/
│   └── sales_intelligence/
│       ├── agents/
│       ├── config/
│       ├── data_pipeline/
│       ├── orchestration/
│       └── tasks/
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/puneethraju43-source/universal-agentic-ai-analytics-dashboard.git
```

### 2. Navigate to the project directory

```bash
cd universal-agentic-ai-analytics-dashboard
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Set the `GROQ_API_KEY` environment variable before running the application.

Never upload your actual API key to GitHub.

### 5. Run the application

```bash
streamlit run dashboard/app.py
```

## 📸 Dashboard Screenshots

Screenshots of the application will be added here.

## 🚀 Future Improvements

- Support for more dataset formats.
- Enhanced AI-driven analytics.
- Improved agent collaboration.
- Advanced interactive visualizations.
- More business intelligence capabilities.

## 👨‍💻 Author

**Puneeth Raju**

GitHub: https://github.com/puneethraju43-source

---

⭐ If you find this project interesting, consider giving the repository a star!
