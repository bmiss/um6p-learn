"""UM6P Learn 2030 — Business Statistics AI Tutor (entry point).

Run:  python -m streamlit run app/main.py --server.address 127.0.0.1
Local single-user demonstrator: no authentication, not for multi-user use.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="UM6P Learn 2030", page_icon="📊",
                   layout="wide")

VIEWS = ROOT / "app" / "views"
navigation = st.navigation({
    "Tutor": [st.Page(VIEWS / "tutor.py", title="AI Course Tutor",
                      icon=":material/school:", default=True),
              st.Page(VIEWS / "guided_tutor.py", title="Guided Problem Tutor",
                      icon=":material/psychology:")],
    "Laboratories": [
        st.Page(VIEWS / "regression_lab.py", title="Regression Lab",
                icon=":material/show_chart:"),
        st.Page(VIEWS / "sampling_lab.py", title="Sampling & CLT Lab",
                icon=":material/bar_chart:"),
        st.Page(VIEWS / "toolkit.py", title="Statistics Toolkit",
                icon=":material/calculate:")],
    "Learning path": [
        st.Page(VIEWS / "diagnostic.py", title="Diagnostic & Progress",
                icon=":material/route:"),
        st.Page(VIEWS / "mit_learn.py", title="MIT Open Learning resources",
                icon=":material/travel_explore:")],
})

navigation.run()
