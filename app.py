import pandas as pd
import streamlit as st
import joblib

# ---------- Page config ----------
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
)

# ---------- Custom CSS ----------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #3b0a45 100%);
        color: #f1f5f9;
    }
    .main-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 900;
        margin-bottom: 0;
        background: linear-gradient(90deg, #f43f5e, #f59e0b, #22d3ee);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-title {
        text-align: center;
        color: #c4b5fd;
        margin-bottom: 1.5rem;
        font-size: 1.05rem;
    }
    /* Tabs */
    button[data-baseweb="tab"] {
        font-weight: 700;
        font-size: 1rem;
        color: #e2e8f0;
    }
    button[data-baseweb="tab"][aria-selected="true"] { color: #22d3ee; }
    div[data-baseweb="tab-highlight"] { background-color: #22d3ee !important; }
    /* Labels */
    label, .stMarkdown p, .stSlider label { color: #e2e8f0 !important; }
    /* Result cards */
    .result-card {
        padding: 1.6rem;
        border-radius: 18px;
        text-align: center;
        margin-top: 1rem;
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    }
    .result-card h2 { margin: 0 0 .4rem 0; color: #ffffff; }
    .result-card p { margin: 0; color: #ffffff; opacity: .95; }
    .result-high { background: linear-gradient(135deg, #be123c, #f43f5e); }
    .result-low  { background: linear-gradient(135deg, #047857, #10b981); }
    /* Metric */
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.15);
        padding: 1rem;
        border-radius: 14px;
    }
    div[data-testid="stMetricValue"] { color: #fbbf24; font-weight: 800; }
    div[data-testid="stMetricLabel"] p { color: #c4b5fd !important; }
    /* Predict button */
    div.stButton > button {
        width: 100%;
        height: 3.2rem;
        font-size: 1.15rem;
        font-weight: 800;
        border-radius: 14px;
        background: linear-gradient(90deg, #f43f5e, #f59e0b);
        color: white;
        border: none;
        box-shadow: 0 6px 20px rgba(244,63,94,0.4);
    }
    div.stButton > button:hover { transform: translateY(-2px); color: white; }
    /* Progress bar */
    div[data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #22d3ee, #f59e0b, #f43f5e);
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b, #312e81);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Load model files (cached) ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    return model, scaler, columns


model, scaler, expected_columns = load_artifacts()

# ---------- Header ----------
st.markdown('<p class="main-title">❤️ Heart Disease Predictor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Built by Gagan · Enter the details below and click Predict</p>',
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This app uses a KNN machine learning model to estimate the risk "
        "of heart disease from a patient's health parameters."
    )
    st.markdown("**Chest Pain Types**")
    st.info(
        "**ATA:** Atypical Angina\n\n"
        "**NAP:** Non-Anginal Pain\n\n"
        "**TA:** Typical Angina\n\n"
        "**ASY:** Asymptomatic"
    )
    st.warning("⚠️ For educational purposes only. This is not medical advice.")

# ---------- Inputs ----------
tab1, tab2, tab3 = st.tabs(["👤 Personal", "🩺 Vitals", "📈 ECG & Exercise"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age", 18, 100, 40)
    with c2:
        sex = st.selectbox("Sex", ["M", "F"], format_func=lambda x: "Male" if x == "M" else "Female")
    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "TA", "ASY"],
        format_func=lambda x: {
            "ATA": "ATA - Atypical Angina",
            "NAP": "NAP - Non-Anginal Pain",
            "TA": "TA - Typical Angina",
            "ASY": "ASY - Asymptomatic",
        }[x],
    )

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        resting_bp = st.number_input("Resting BP (mm Hg)", 80, 200, 120)
    with c2:
        cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"],
            format_func=lambda x: "Yes" if x == "Y" else "No",
        )
    with c2:
        st_slop = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
        oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
    max_hr = st.slider("Max Heart Rate", 60, 220, 150)

st.divider()

# ---------- Predict ----------
if st.button("🔍 Predict"):
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slop_" + st_slop: 1,
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    with st.spinner("Analyzing..."):
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        proba = model.predict_proba(scaled_input)[0][1]  # P(heart disease)

    if prediction == 1:
        st.markdown(
            '<div class="result-card result-high"><h2>⚠️ High Risk of Heart Disease</h2>'
            "<p>Please consult a doctor for a proper checkup.</p></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="result-card result-low"><h2>✅ Low Risk of Heart Disease</h2>'
            "<p>Keep up the healthy lifestyle!</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("&nbsp;")
    st.metric("Risk Probability", f"{proba * 100:.1f}%")
    st.progress(float(proba))

    with st.expander("📋 Input summary"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": ["Age", "Sex", "Chest Pain", "Resting BP", "Cholesterol",
                                "Fasting BS", "Resting ECG", "Max HR", "Exercise Angina",
                                "Oldpeak", "ST Slope"],
                    "Value": [age, sex, chest_pain, resting_bp, cholesterol,
                              fasting_bs, resting_ecg, max_hr, exercise_angina,
                              oldpeak, st_slop],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )