import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI

# --- PAGE SETUP ---
st.set_page_config(page_title="Insightify – AI Data Summarizer", page_icon="📊", layout="wide")

st.title("📊 Insightify – AI Data Summarizer")
st.write("Upload a CSV or Excel file to generate automatic AI insights from your data!")

# --- API KEY INPUT ---
api_key = st.text_input(
    "Enter your OpenAI API key",
    type="password",
    help="Get your API key from https://platform.openai.com/account/api-keys"
) or os.getenv("OPENAI_API_KEY")

# --- FILE UPLOAD ---
uploaded_file = st.file_uploader("Upload your data file", type=["csv", "xlsx"])

if uploaded_file and api_key:
    try:
        # --- READ FILE ---
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.subheader("👀 Data Preview")
        st.dataframe(df.head())

        st.write(f"📊 Dataset contains **{df.shape[0]} rows** and **{df.shape[1]} columns**.")

        # --- SAMPLE LARGE FILES ---
        MAX_ROWS = 2000
        if df.shape[0] > MAX_ROWS:
            st.warning(f"⚠️ Large dataset detected ({df.shape[0]} rows). Sampling {MAX_ROWS} rows for analysis to save time and API cost.")
            df = df.sample(MAX_ROWS, random_state=42)

        # --- BASIC STATS ---
        st.subheader("📈 Basic Statistics")
        st.write(df.describe(include='all'))

        # --- VISUALIZATIONS ---
        st.subheader("📊 Data Visualizations")

        numeric_cols = df.select_dtypes(include=['number'])
        if not numeric_cols.empty:
            st.markdown("### 📉 Numeric Distributions")

            for col in numeric_cols.columns[:4]:
                fig, ax = plt.subplots()
                ax.hist(df[col].dropna(), bins=30)
                ax.set_title(f"Distribution of {col}")
                ax.set_xlabel(col)
                ax.set_ylabel("Frequency")
                st.pyplot(fig)
                plt.close(fig)

            # Correlation Explorer
            if numeric_cols.shape[1] > 1:
                st.markdown("### 🔍 Correlation Explorer")
                x_col = st.selectbox("Select X column", options=numeric_cols.columns, index=0)
                y_col = st.selectbox("Select Y column", options=numeric_cols.columns, index=1)

                if x_col and y_col:
                    fig, ax = plt.subplots()
                    ax.scatter(df[x_col], df[y_col], alpha=0.6)
                    ax.set_xlabel(x_col)
                    ax.set_ylabel(y_col)
                    ax.set_title(f"{x_col} vs {y_col}")
                    st.pyplot(fig)
                    plt.close(fig)

                    corr_value = df[x_col].corr(df[y_col])
                    st.metric(label="Correlation Coefficient", value=f"{corr_value:.2f}")

                # Correlation Heatmap
                st.markdown("### 🔥 Correlation Heatmap")
                fig, ax = plt.subplots()
                sns.heatmap(numeric_cols.corr(), annot=True, cmap="coolwarm", ax=ax)
                st.pyplot(fig)
                plt.close(fig)

        # --- CATEGORICAL CHARTS ---
        categorical_cols = df.select_dtypes(exclude=['number'])
        if not categorical_cols.empty:
            st.markdown("### 🧩 Categorical Insights")

            for col in categorical_cols.columns[:3]:  # Limit to 3 charts
                value_counts = df[col].value_counts().head(10)
                fig, ax = plt.subplots()
                value_counts.plot(kind="bar", ax=ax)
                ax.set_title(f"Top 10 Categories in {col}")
                ax.set_ylabel("Count")
                st.pyplot(fig)
                plt.close(fig)

        # --- AI INSIGHTS ---
        st.subheader("🧠 AI Insights")

        client = OpenAI(api_key=api_key)

        numeric_summary = numeric_cols.describe().to_string() if not numeric_cols.empty else "No numeric columns."
        numeric_missing = numeric_cols.isnull().sum().to_string() if not numeric_cols.empty else "N/A"

        categorical_summary = categorical_cols.describe().to_string() if not categorical_cols.empty else "No categorical columns."
        categorical_missing = categorical_cols.isnull().sum().to_string() if not categorical_cols.empty else "N/A"

        # --- PREPARE PROMPT ---
        prompt = f"""
        You are a data analyst. Summarize this dataset in clear English.

        NUMERIC COLUMNS:
        Summary statistics:
        {numeric_summary}

        Missing values:
        {numeric_missing}

        CATEGORICAL COLUMNS:
        Summary statistics:
        {categorical_summary}

        Missing values:
        {categorical_missing}

        Highlight key trends, correlations, and outliers. Be concise and insightful.
        """

        with st.spinner("Generating AI summary..."):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a helpful data analyst."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=500,
                    temperature=0.5
                )
                summary = response.choices[0].message.content
                st.success("✅ AI Summary Generated!")
                st.write(summary)

            except Exception as e:
                if "quota" in str(e).lower():
                    st.error("⚠️ OpenAI quota exceeded. Please check your plan or billing details.")
                else:
                    st.error(f"⚠️ OpenAI API error: {e}")

    except Exception as e:
        st.error(f"Error reading file: {e}")

elif uploaded_file and not api_key:
    st.warning("⚠️ Please enter your OpenAI API key to generate AI insights.")
