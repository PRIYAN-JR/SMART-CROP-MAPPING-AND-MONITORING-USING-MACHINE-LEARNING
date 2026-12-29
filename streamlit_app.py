import streamlit as st

st.set_page_config(page_title="SMART CROP MAPPING AND MONITORING USING MACHINE LEARNING", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

page = st.navigation(
    [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("app_pages/predictions.py", title="Crop analysis", icon=":material/monitor_heart:"),
        st.Page("app_pages/health.py", title="Crop health", icon=":material/health_and_safety:"),
        st.Page("app_pages/field_sensors.py", title="Field Sensors", icon=":material/sensors:"),
    ]
)
page.run()
