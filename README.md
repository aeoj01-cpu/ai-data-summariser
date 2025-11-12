# 📊 Insightify – AI Data Summarizer

Insightify is an interactive Streamlit web app that automatically analyses uploaded datasets (CSV or Excel) and generates AI-powered insights using OpenAI's GPT models.

## 🚀 Features
- Upload CSV or Excel files directly
- Automatic summary statistics and data visualizations
- Correlation analysis and heatmaps
- AI-generated narrative insights powered by GPT
- Supports both numeric and categorical data

## 🧠 How It Works
Insightify reads your dataset, performs basic analysis and visualizations, then uses OpenAI’s API to produce concise, human-readable summaries highlighting trends, correlations, and outliers.

## 🧰 Requirements
All dependencies are listed in `requirements.txt`.

## 💻 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
