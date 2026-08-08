"""
streamlit_app.py
----------------
A visual web tool for the heart disease model. Anyone can use it in a browser —
no coding, no command line.

To run on your own computer:
    streamlit run streamlit_app.py

To publish it free on the internet, see PUBLISH_GUIDE.md
"""

import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "heart_model.joblib"

st.set_page_config(page_title="Heart Disease Risk Screening", page_icon="+", layout="centered")

st.markdown("""
<style>
    :root {
        color-scheme: light;
    }
    .stApp {
        background: linear-gradient(135deg, #fff4c2 0%, #ffd6e8 40%, #dcecff 80%, #dff8ea 100%);
    }
    .stApp, .stApp p, .stApp label, .stApp .caption {
        color: #111111;
    }
    h1, h2, h3, h4,
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        color: #000000 !important;
        font-family: Georgia, serif;
        font-weight: 700;
        letter-spacing: -0.5px;
        text-shadow: 0 1px 1px rgba(0,0,0,0.08);
    }
    .result-box {
        padding: 22px 26px;
        border-radius: 12px;
        margin-top: 8px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12);
    }
    .flag  { background: linear-gradient(90deg, #ffd9d9, #fff2f2); border-left: 6px solid #c0392b; }
    .clear { background: linear-gradient(90deg, #dff8e8, #f3fff7); border-left: 6px solid #27865a; }
    .result-title { font-size: 21px; font-weight: 700; margin-bottom: 4px; color: #000000; }
    .caption { color: #4a4a4a; font-size: 14px; }
    div.stButton > button {
        background: linear-gradient(90deg, #6a5cff, #ff7aa2);
        color: white;
        border: none;
        border-radius: 999px;
        padding: 0.6rem 1.2rem;
        font-weight: 700;
        box-shadow: 0 4px 10px rgba(106, 92, 255, 0.25);
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #5b4ee0, #f35c90);
        color: white;
        transform: translateY(-1px);
    }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.7);
        border-radius: 10px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["features"]


model, features = load_model()

st.title("Heart Disease Risk Screening")
st.markdown(
    '<p class="caption">Enter a patient\'s test results below. '
    'This is a statistical learning tool, not a diagnostic device.</p>',
    unsafe_allow_html=True,
)

if model is None:
    st.error(
        "Model file not found. Make sure `heart_model.joblib` is in the same "
        "folder as this app."
    )
    st.stop()

st.divider()

# ---------- Patient basics ----------
st.subheader("Patient")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age (years)", 18, 100, 55)
with c2:
    sex_label = st.selectbox("Sex", ["Male", "Female"])
    # Dataset codes sex as 0 = male, 1 = female (see README)
    sex = 0 if sex_label == "Male" else 1

# ---------- Vitals and bloods ----------
st.subheader("Vitals and bloodwork")
c1, c2 = st.columns(2)
with c1:
    trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = st.number_input("Serum cholesterol (mg/dL)", 100, 600, 240)
with c2:
    thalach = st.number_input("Max heart rate in stress test (bpm)", 60, 220, 150)
    fbs = 1 if st.selectbox(
        "Fasting blood sugar above 120 mg/dL", ["No", "Yes"]) == "Yes" else 0

# ---------- Symptoms and cardiac tests ----------
st.subheader("Symptoms and cardiac testing")
c1, c2 = st.columns(2)
with c1:
    cp = ["Typical angina", "Atypical angina", "Non-anginal pain",
          "Asymptomatic"].index(
        st.selectbox("Chest pain type",
                     ["Typical angina", "Atypical angina", "Non-anginal pain",
                      "Asymptomatic"]))
    exang = 1 if st.selectbox(
        "Chest pain brought on by exercise", ["No", "Yes"]) == "Yes" else 0
    restecg = ["Normal", "ST-T wave abnormality",
               "Left ventricular hypertrophy"].index(
        st.selectbox("Resting ECG result",
                     ["Normal", "ST-T wave abnormality",
                      "Left ventricular hypertrophy"]))
with c2:
    oldpeak = st.number_input("ST depression after exercise", 0.0, 7.0, 1.0, step=0.1)
    slope = ["Upsloping", "Flat", "Downsloping"].index(
        st.selectbox("Slope of peak exercise ST segment",
                     ["Upsloping", "Flat", "Downsloping"]))
    ca = st.selectbox("Major vessels seen on fluoroscopy", [0, 1, 2, 3, 4])

thal = ["Normal", "Fixed defect", "Reversible defect", "Not described"].index(
    st.selectbox("Thallium stress test",
                 ["Normal", "Fixed defect", "Reversible defect", "Not described"]))

st.divider()

with st.expander("Sensitivity setting"):
    st.write(
        "Lowering the threshold flags more patients as at-risk. You catch more "
        "true cases but also raise more false alarms — the same trade-off as any "
        "screening test."
    )
    threshold = st.slider("Flag as at-risk when risk score is above", 0.20, 0.80, 0.50, 0.05)

if st.button("Check risk", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }])[features]

    proba = float(model.predict_proba(row)[0][1])
    flagged = proba >= threshold

    st.markdown(
        f"""<div class="result-box {'flag' if flagged else 'clear'}">
        <div class="result-title">{'Flagged for follow-up' if flagged
        else 'Not flagged'}</div>
        <div>Risk score: <b>{proba:.0%}</b> &nbsp;·&nbsp; threshold {threshold:.0%}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.progress(proba)

    st.caption(
        "This score comes from a pattern-matching model trained on 302 patient "
        "records collected at the Cleveland Clinic in 1988. It has not been "
        "clinically validated, is not approved for medical use, and must not be "
        "used to make decisions about a real patient's care. Any clinical concern "
        "belongs with a physician."
    )

st.divider()
st.caption("Educational demonstration project · Not a medical device")
