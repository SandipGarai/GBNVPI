import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="GBNVPI Analysis Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Sidebar (ONLY file handling)
# --------------------------------------------------
st.sidebar.title("GBNVPI Platform")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# Sample data download
try:
    sample_df = pd.read_csv("data.csv")
    st.sidebar.download_button(
        "Download Sample Data",
        data=sample_df.to_csv(index=False),
        file_name="sample_data.csv",
        mime="text/csv"
    )
except:
    st.sidebar.info("Sample data file not found")

# --------------------------------------------------
# Main Tabs (ABOUT FIRST, THEN RESULTS)
# --------------------------------------------------
tab_about, tab_results = st.tabs(["About", "Main Analysis"])

# --------------------------------------------------
# ABOUT TAB
# --------------------------------------------------
with tab_about:
    st.title("About GBNVPI Analysis Platform")

    st.markdown("""
    ### What is GBNVPI?

    **GBNV Protection Index (GBNVPI)** integrates disease severity and viral load
    using **PCA-based multivariate analysis**. It provides a single quantitative
    value representing overall antiviral protection.

    ### Key Metrics
    - Disease Severity Index (DSI)
    - Relative Fold Viral Load (RFVL)
    - Relative Fold Reduction (RFD)
    - GBNV Protection Index (GBNVPI)

    ### Data Preparation Guidelines
    - Input file must be in CSV format
    - Mandatory columns: `Plant`, `Treatment`, `DSI`, `RFVL`
    - `T1` is treated as the control for RFD calculation
    - Replication order must be consistent across treatments

    ### Reference
    Manik, S., Gupta, D., Singh, O.W. et al. Doubling down on groundnut bud necrosis virus: combined dsRNAs targeting non-structural (NSs) and nucleocapsid (NP) genes confer superior resistance. Planta 262, 105 (2025). https://doi.org/10.1007/s00425-025-04824-9 
    """)

# --------------------------------------------------
# MAIN ANALYSIS TAB
# --------------------------------------------------
with tab_results:
    st.title("GBNVPI and RFD Analysis")

    if uploaded_file is None:
        st.info("Please upload a CSV file from the sidebar to begin analysis.")
    else:
        df = pd.read_csv(uploaded_file)

        required_cols = {"Plant", "Treatment", "DSI", "RFVL"}
        if not required_cols.issubset(df.columns):
            st.error("CSV file does not contain required columns.")
        else:
            data = df.copy()
            data["RFD"] = np.nan
            data["GBNVPI"] = np.nan

            plants = data["Plant"].unique()

            # -------------------------------
            # RFD Calculation
            # -------------------------------
            for plant in plants:
                plant_data = data[data["Plant"] == plant]
                t1_data = plant_data[plant_data["Treatment"] == "T1"]

                for idx, row in plant_data.iterrows():
                    if row["Treatment"] == "T1":
                        data.loc[idx, "RFD"] = 0
                    else:
                        pos = plant_data[
                            plant_data["Treatment"] == row["Treatment"]
                        ].index.get_loc(idx)

                        if pos < len(t1_data):
                            t1_rfvl = t1_data.iloc[pos]["RFVL"]
                            if row["RFVL"] != 0:
                                data.loc[idx, "RFD"] = t1_rfvl / row["RFVL"]

            # -------------------------------
            # GBNVPI Calculation (PCA-based)
            # -------------------------------
            features = ["DSI", "RFVL"]

            for plant in plants:
                plant_df = data[data["Plant"] == plant].dropna(subset=features)

                if plant_df.empty:
                    continue

                scaler = MinMaxScaler()
                scaled = scaler.fit_transform(plant_df[features])

                pca = PCA(n_components=1)
                pc1 = pca.fit_transform(scaled)

                gbnvpi = 1 - MinMaxScaler().fit_transform(pc1)
                data.loc[plant_df.index, "GBNVPI"] = gbnvpi.flatten()

            # -------------------------------
            # Results Table (native CSV download via menu)
            # -------------------------------
            st.subheader("Results Table")
            st.dataframe(
                data,
                use_container_width=True,
                hide_index=True
            )

# --------------------------------------------------
# Fixed Footer (always visible)
# --------------------------------------------------
st.markdown("""
<style>
#fixed-footer {
    position: fixed;
    bottom: 0;
    left: 0;
    width: 100%;
    background-color: rgba(0,0,0,0.05);
    padding: 8px;
    font-size: 14px;
    z-index: 100;
}
</style>

<div id="fixed-footer">
    <p style="text-align:center;">
        <strong>GBNVPI Analysis Platform</strong> · Version 1.0 · © 2025 &nbsp;|&nbsp;
        <a href="https://scholar.google.com/citations?user=qVfwLrYAAAAJ&hl=en&oi=ao" target="_blank">
            Dr. Suryakant Manik
        </a> ·
        <a href="https://scholar.google.com/citations?user=Es-kJk4AAAAJ&hl=en" target="_blank">
            Dr. Sandip Garai
        </a> ·
        <a href="https://scholar.google.com/citations?user=0dQ7Sf8AAAAJ&hl=en&oi=ao" target="_blank">
            Dr. Kanaka K K
        </a> ·
        <a href="https://www.researchgate.net/profile/Suman-Dutta-7" target="_blank">
            Dr. Suman Dutta
        </a>
        &nbsp;|&nbsp;
        <a href="mailto:drgaraislab@gmail.com">Contact</a>
    </p>
</div>
""", unsafe_allow_html=True)
