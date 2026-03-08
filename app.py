import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tempfile
import os

# ML & PDF Imports
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

# ---------------------------------------------------
# CONFIG & HELPERS
# ---------------------------------------------------
st.set_page_config(page_title="Pro Analytics 2026", layout="wide", page_icon=":chart_with_upwards_trend:")

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

def detect_columns(df):
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    return numeric_cols, categorical_cols

def save_plot_for_pdf(fig):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return tmp.name

# ---------------------------------------------------
# AI SUMMARY & PDF ENGINE
# ---------------------------------------------------

def generate_ai_text_summary(df, num_cols):
    summary = [f"Analysis based on {len(df)} records."]
    if num_cols:
        col = num_cols[0]
        summary.append(f"Primary Average ({col}): {df[col].mean():.2f}.")
    return " ".join(summary)

def generate_pdf_report(df, num_cols):
    styles = getSampleStyleSheet()
    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    doc = SimpleDocTemplate(temp_pdf.name, pagesize=letter)
    elements = []

    elements.append(Paragraph("Data Insight Report", styles["Title"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(generate_ai_text_summary(df, num_cols), styles["Normal"]))
    
    if num_cols:
        elements.append(Spacer(1, 20))
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.histplot(df[num_cols[0]], kde=True, ax=ax, color='teal')
        path = save_plot_for_pdf(fig)
        elements.append(Image(path, width=5*inch, height=2.5*inch))

    doc.build(elements)
    return temp_pdf.name

# ---------------------------------------------------
# MAIN APP
# ---------------------------------------------------

def main():
    st.title(" AI Automation Analytics Pro")
    
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:
        raw_df = load_data(uploaded_file)
        num_cols, cat_cols = detect_columns(raw_df)

        # --- SIMPLE SIDEBAR FILTERS ---
        st.sidebar.header(" Quick Filters")
        
        # 1. Global Search
        search_query = st.sidebar.text_input(" Search Keyword", placeholder="Type to filter...")
        
        # 2. Simple Category Dropdown
        filtered_df = raw_df.copy()
        if cat_cols:
            target_cat_col = st.sidebar.selectbox("Filter by Column", ["No Filter"] + cat_cols)
            if target_cat_col != "No Filter":
                options = ["All"] + list(raw_df[target_cat_col].unique())
                selection = st.sidebar.selectbox(f"Select {target_cat_col}", options)
                if selection != "All":
                    filtered_df = filtered_df[filtered_df[target_cat_col] == selection]

        # Apply Global Search
        if search_query:
            filtered_df = filtered_df[filtered_df.apply(lambda r: r.astype(str).str.contains(search_query, case=False).any(), axis=1)]

        st.sidebar.divider()
        st.sidebar.write(f"Showing **{len(filtered_df)}** rows")

        # Tabs
        tab_ov, tab_viz, tab_ml, tab_pdf = st.tabs(["Overview", " Visuals", " AI Prediction", " PDF Report"])

        with tab_ov:
            st.subheader("Filtered Results")
            st.dataframe(filtered_df.head(20), width="stretch")
            
            c1, c2 = st.columns(2)
            c1.metric("Current Records", len(filtered_df))
            if num_cols:
                c2.metric(f"Avg {num_cols[0]}", round(filtered_df[num_cols[0]].mean(), 2))

        with tab_viz:
            st.subheader("Data Visualizations")
            if not filtered_df.empty and num_cols:
                # NEW VISUALIZATION OPTIONS
                viz_type = st.selectbox("Select Chart Type", [
                    "Histogram (Distribution)", 
                    "Box Plot (Outliers)", 
                    "Scatter Plot (Relationships)", 
                    "Violin Plot (Density)",
                    "Correlation Matrix",
                    "Categorical Bar Chart"
                ])
                
                fig, ax = plt.subplots(figsize=(10, 5))
                
                if viz_type == "Histogram (Distribution)":
                    col = st.selectbox("Column", num_cols)
                    sns.histplot(filtered_df[col], kde=True, ax=ax, color='teal')
                    ax.set_title(f"Distribution of {col}")

                elif viz_type == "Box Plot (Outliers)":
                    col = st.selectbox("Column", num_cols)
                    sns.boxplot(x=filtered_df[col], ax=ax, color='salmon')
                    ax.set_title(f"Outlier Analysis for {col}")
                    

                elif viz_type == "Scatter Plot (Relationships)":
                    if len(num_cols) >= 2:
                        x_axis = st.selectbox("X Axis", num_cols, index=0)
                        y_axis = st.selectbox("Y Axis", num_cols, index=1)
                        sns.scatterplot(data=filtered_df, x=x_axis, y=y_axis, ax=ax)
                        # Adding a trend line
                        sns.regplot(data=filtered_df, x=x_axis, y=y_axis, scatter=False, ax=ax, color='red')
                        ax.set_title(f"{y_axis} vs {x_axis}")
                    else:
                        st.warning("Need at least 2 numeric columns for a scatter plot.")

                elif viz_type == "Violin Plot (Density)":
                    col = st.selectbox("Column", num_cols)
                    sns.violinplot(x=filtered_df[col], ax=ax, color='orchid')
                    ax.set_title(f"Density Distribution of {col}")
                    

                elif viz_type == "Correlation Matrix":
                    if len(num_cols) > 1:
                        sns.heatmap(filtered_df[num_cols].corr(), annot=True, cmap="mako", ax=ax)
                        ax.set_title("Feature Correlation")
                    else:
                        st.warning("Need at least 2 numeric columns for correlation.")

                elif viz_type == "Categorical Bar Chart":
                    if cat_cols:
                        c_col = st.selectbox("Category", cat_cols)
                        n_col = st.selectbox("Value to Measure", num_cols)
                        avg_data = filtered_df.groupby(c_col)[n_col].mean().sort_values(ascending=False).head(10)
                        avg_data.plot(kind='bar', ax=ax, color='skyblue')
                        ax.set_ylabel(f"Average {n_col}")
                        ax.set_title(f"Top 10 {c_col} by {n_col}")
                    else:
                        st.warning("No categorical columns found.")
                
                st.pyplot(fig)
            else:
                st.warning("No data found to visualize.")

        with tab_ml:
            st.subheader("AI Predictive Model")
            if len(num_cols) >= 2 and len(filtered_df) > 10:
                target = st.selectbox("Target to Predict", num_cols)
                X = filtered_df[[c for c in num_cols if c != target]].fillna(0)
                y = filtered_df[target].fillna(filtered_df[target].mean())
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
                model = RandomForestRegressor().fit(X_train, y_train)
                st.info(f"Model R² Score: {model.score(X_test, y_test):.4f}")
            else:
                st.error("Insufficient data for ML.")

        with tab_pdf:
            st.subheader("Export Report")
            if st.button("Download PDF Insight"):
                path = generate_pdf_report(filtered_df, num_cols)
                with open(path, "rb") as f:
                    st.download_button("Click to Download", f, "Analysis_Report.pdf", "application/pdf")

    else:
        st.info("Please upload a CSV file to begin.")

if __name__ == "__main__":
    main()