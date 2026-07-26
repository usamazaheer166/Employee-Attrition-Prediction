import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="🧑‍💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# CUSTOM CSS (Dark Theme)
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Poppins', sans-serif;
    }

    #MainMenu {visibility: visible;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background: linear-gradient(160deg, #1a1f3c 0%, #241b3f 45%, #2d1b42 100%);
    }

    /* ---- Hero header ---- */
    .hero {
        background: linear-gradient(120deg, #6a3cc4 0%, #9c3fc4 50%, #d4457e 100%);
        padding: 42px 40px;
        border-radius: 22px;
        margin-bottom: 28px;
        box-shadow: 0 15px 40px rgba(154, 63, 196, 0.35);
        position: relative;
        overflow: hidden;
    }
    .hero h1 {
        color: white;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: rgba(255,255,255,0.92);
        font-size: 1.05rem;
        margin-top: 8px;
        font-weight: 300;
    }

    /* ---- Cards ---- */
    .glass-card {
        background: #2a2450;
        border: 1px solid rgba(158, 121, 255, 0.25);
        border-radius: 18px;
        padding: 26px;
        margin-bottom: 20px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .glass-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 14px 30px rgba(154, 63, 196, 0.25);
        border-color: rgba(158, 121, 255, 0.5);
    }

    .metric-card {
        background: #2a2450;
        border: 1px solid rgba(158, 121, 255, 0.25);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
    }
    .metric-card .val {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(120deg, #ff9f68, #ff5e9c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card .lbl {
        color: #b8b0e0;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    h1, h2, h3, h4, p, li, span, label, div {
        color: #eae7fb;
    }

    h2.section-title {
        font-weight: 700;
        font-size: 1.5rem;
        border-left: 5px solid #ff5e9c;
        padding-left: 14px;
        margin-top: 10px;
        margin-bottom: 18px;
        color: #ffb088;
    }

    .badge {
        display: inline-block;
        background: rgba(255, 94, 156, 0.15);
        border: 1px solid rgba(255, 94, 156, 0.45);
        color: #ffb088;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 4px 6px 4px 0;
    }

    /* ---- Buttons ---- */
    .stButton>button {
        background: linear-gradient(120deg, #6a3cc4 0%, #ff5e9c 100%);
        color: white;
        font-weight: 600;
        font-size: 1.05rem;
        border: none;
        border-radius: 12px;
        padding: 14px 0;
        width: 100%;
        box-shadow: 0 8px 22px rgba(154, 63, 196, 0.45);
        transition: transform 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(255, 94, 156, 0.5);
    }

    /* ---- Result boxes ---- */
    .result-box {
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        margin-top: 10px;
        box-shadow: 0 15px 35px rgba(0,0,0,0.4);
    }
    .risk-high { background: linear-gradient(120deg, #e14e5c, #ff9a3d); }
    .risk-low  { background: linear-gradient(120deg, #17a673, #4ecca3); }

    .result-box h2 { color: white; font-size: 1.8rem; margin: 0 0 6px 0; }
    .result-box p  { color: rgba(255,255,255,0.92); font-size: 1rem; margin: 0; }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #2a2450;
        border: 1px solid rgba(158, 121, 255, 0.25);
        padding: 8px;
        border-radius: 14px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        color: #b8b0e0;
        font-weight: 600;
        padding: 10px 22px;
    }
    .stTabs [data-baseweb="tab"] p {
        color: inherit;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, #6a3cc4, #ff5e9c);
        color: white !important;
    }
    .stTabs [aria-selected="true"] p {
        color: white !important;
    }

    section[data-testid="stSidebar"] {
        background: #191433;
    }
    section[data-testid="stSidebar"] * {
        color: #eae7fb !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #ff9f68 !important;
    }

    /* ------------------------------------------------------------------
       SELECT / DROPDOWN FIX — makes text visible in BOTH light & dark
       Streamlit themes. Targets the BaseWeb select/combobox widgets used
       by st.selectbox, st.select_slider and multiselect.
    ------------------------------------------------------------------ */
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #1c2b3a !important;
        background-color: #ffffff !important;
    }
    div[data-baseweb="select"] > div {
        border: 1px solid #2a323d !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="select"] svg {
        fill: #1c2b3a !important;
    }
    /* the open dropdown menu / listbox that pops up */
    div[data-baseweb="popover"] li,
    div[data-baseweb="popover"] li span,
    ul[role="listbox"] li,
    ul[role="listbox"] li span {
        color: #1c2b3a !important;
        background-color: #ffffff !important;
    }
    ul[role="listbox"] li:hover {
        background-color: #e6f4f3 !important;
    }
    /* number input & text input fields */
    .stNumberInput input,
    .stTextInput input {
        color: #eae7fb !important;
        background-color: #2a2450 !important;
        border: 1px solid rgba(158, 121, 255, 0.3) !important;
    }
    /* slider labels/values */
    .stSlider label, .stSelectSlider label {
        color: #eae7fb !important;
    }
    div[data-testid="stTickBarMin"], div[data-testid="stTickBarMax"] {
        color: #b8b0e0 !important;
    }

    .footer-note {
        text-align: center;
        color: #8a80b8;
        font-size: 0.82rem;
        margin-top: 40px;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# LOAD MODEL & DATA
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("employee_attrition_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("HR-Employee-Attrition.csv")


model = load_model()
df = load_data()

FIXED_COLS = {
    "EmployeeCount": 1,
    "StandardHours": 80,
    "Over18": "Y",
}

FEATURE_ORDER = [
    "Age", "BusinessTravel", "DailyRate", "Department", "DistanceFromHome",
    "Education", "EducationField", "EmployeeCount", "EmployeeNumber",
    "EnvironmentSatisfaction", "Gender", "HourlyRate", "JobInvolvement",
    "JobLevel", "JobRole", "JobSatisfaction", "MaritalStatus", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "Over18", "OverTime",
    "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction",
    "StandardHours", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧑‍💼 Attrition AI")
    st.markdown("---")
    st.markdown("""
    This app uses a trained **Machine Learning model** to
    predict whether an employee is likely to leave the company.

    **Model:** Support Vector Machine (SVM)
    **Balancing:** class_weight = "balanced"
    """)
    st.markdown("---")
    st.markdown("### 📊 Dataset Snapshot")
    st.metric("Total Employees", f"{df.shape[0]:,}")
    st.metric("Features Used", f"{df.shape[1]-1}")
    attr_rate = (df["Attrition"] == "Yes").mean() * 100
    st.metric("Historical Attrition Rate", f"{attr_rate:.1f}%")
    st.markdown("---")
    st.caption("Built with ❤️ using Streamlit & Scikit-learn")

# ----------------------------------------------------------------------------
# TABS
# ----------------------------------------------------------------------------
tab_home, tab_about, tab_predict = st.tabs(["🏠  Home", "ℹ️  About", "🔮  Predict Attrition"])

# ============================================================================
# HOME TAB
# ============================================================================
with tab_home:
    st.markdown("""
    <div class="hero">
        <h1>🧑‍💼 Employee Attrition Prediction System</h1>
        <p>AI-powered insight into which employees are at risk of leaving — helping HR teams act before it's too late.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card"><div class="val">{df.shape[0]:,}</div>
        <div class="lbl">Employee Records</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><div class="val">{df.shape[1]-1}</div>
        <div class="lbl">Features</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card"><div class="val">{attr_rate:.1f}%</div>
        <div class="lbl">Attrition Rate</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown("""<div class="metric-card"><div class="val">SVM</div>
        <div class="lbl">Final Model</div></div>""", unsafe_allow_html=True)

    st.write("")

    st.markdown('<h2 class="section-title">👋 Welcome</h2>', unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-card">
    Welcome to the <b>Employee Attrition Prediction System</b> — an AI-powered tool built to help
    HR teams identify employees who are at risk of leaving the organization, before it actually
    happens. Head over to the <b>Predict Attrition</b> tab to run a prediction for an employee,
    or visit the <b>About</b> tab to learn more about how this project was built.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<h2 class="section-title">📈 Attrition by Department</h2>', unsafe_allow_html=True)
    dept_attr = (
        df.groupby("Department")["Attrition"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Attrition %")
    )
    fig = px.bar(
        dept_attr, x="Department", y="Attrition %",
        color="Attrition %", color_continuous_scale=["#38ef7d", "#f45c43"],
        text_auto=".1f"
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#eae7fb", height=340, margin=dict(l=10, r=10, t=20, b=10),
        coloraxis_showscale=False
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<h2 class="section-title">🚀 Quick Start</h2>', unsafe_allow_html=True)
    q1, q2, q3 = st.columns(3)
    with q1:
        st.markdown("""<div class="glass-card">
        <b>Step 1</b><br>Go to the <b>Predict Attrition</b> tab.
        </div>""", unsafe_allow_html=True)
    with q2:
        st.markdown("""<div class="glass-card">
        <b>Step 2</b><br>Fill in the employee's details across the form sections.
        </div>""", unsafe_allow_html=True)
    with q3:
        st.markdown("""<div class="glass-card">
        <b>Step 3</b><br>Click <i>Predict</i> to get the attrition risk instantly.
        </div>""", unsafe_allow_html=True)

    st.markdown('<p class="footer-note">Employee Attrition Predictor · Built for HR Analytics Portfolio Project</p>', unsafe_allow_html=True)

# ============================================================================
# ABOUT TAB
# ============================================================================
with tab_about:
    st.markdown("""
    <div class="hero">
        <h1>ℹ️ About This Project</h1>
        <p>The story, methodology, and technology behind the Employee Attrition Predictor.</p>
    </div>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.markdown('<h2 class="section-title">📌 Project Overview</h2>', unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
        Employee attrition — when valuable employees leave a company — is a costly problem for
        any organization. Hiring and training a replacement consumes both time and money.
        <br><br>
        This project trains machine learning models on the <b>IBM HR Analytics Employee Attrition
        dataset</b> to predict whether an employee is <b>likely to leave the company in the
        future</b>, based on their demographic, job-related, and satisfaction information.
        <br><br>
        HR teams can use this tool to spot early warning signs and proactively apply retention
        strategies — such as salary reviews, role changes, or work-life balance improvements.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<h2 class="section-title">⚙️ How It Works</h2>', unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
        <b>1. Data Preprocessing</b> — Numeric features were scaled using StandardScaler,
        while categorical features were converted using OneHotEncoding.<br><br>
        <b>2. Handling Imbalanced Data</b> — Three approaches were tested: baseline,
        SMOTE oversampling, and class-weight balancing.<br><br>
        <b>3. Model Selection</b> — Multiple algorithms (Logistic Regression, Random Forest,
        Decision Tree, Gradient Boosting, XGBoost, SVM) were compared on Precision, Recall,
        F1-score, and ROC-AUC.<br><br>
        <b>4. Final Model</b> — <b>SVM with class_weight="balanced"</b> delivered the best
        overall balance between Recall and Precision, so it was selected as the final model.
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown('<h2 class="section-title">🧠 Model Details</h2>', unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
        <span class="badge">Algorithm: SVM</span>
        <span class="badge">class_weight: balanced</span>
        <span class="badge">Scaler: StandardScaler</span>
        <span class="badge">Encoding: OneHotEncoder</span>
        <span class="badge">Pipeline: imblearn</span>
        <span class="badge">Probability: Enabled</span>
        <br><br>
        Approximate final evaluation (test set):
        <ul>
        <li><b>Accuracy:</b> ~0.82</li>
        <li><b>F1-score:</b> ~0.51</li>
        <li><b>Recall:</b> ~0.60</li>
        <li><b>ROC-AUC:</b> ~0.79</li>
        </ul>
        <i>Note: Since the dataset is imbalanced, Recall and F1-score were prioritized
        over raw Accuracy.</i>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<h2 class="section-title">🛠️ Tech Stack</h2>', unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
        <span class="badge">Python</span>
        <span class="badge">Streamlit</span>
        <span class="badge">Scikit-learn</span>
        <span class="badge">Imbalanced-learn</span>
        <span class="badge">XGBoost</span>
        <span class="badge">Pandas</span>
        <span class="badge">Plotly</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<p class="footer-note">Employee Attrition Predictor · Built for HR Analytics Portfolio Project</p>', unsafe_allow_html=True)

# ============================================================================
# PREDICTION TAB
# ============================================================================
with tab_predict:
    st.markdown("""
    <div class="hero">
        <h1>🔮 Predict Employee Attrition</h1>
        <p>Fill in the employee's details and get an instant AI-powered risk assessment.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):

        st.markdown('<h2 class="section-title">👤 Personal Information</h2>', unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            age = st.number_input("Age", 18, 60, 30)
        with p2:
            gender = st.selectbox("Gender", ["Male", "Female"])
        with p3:
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        with p4:
            distance_from_home = st.number_input("Distance From Home (km)", 1, 29, 5)

        st.markdown('<h2 class="section-title">🏢 Job Information</h2>', unsafe_allow_html=True)
        j1, j2, j3 = st.columns(3)
        with j1:
            department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
            job_role = st.selectbox("Job Role", [
                "Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative", "Manager",
                "Sales Representative", "Research Director", "Human Resources"
            ])
        with j2:
            job_level = st.slider("Job Level", 1, 5, 2)
            business_travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
        with j3:
            over_time = st.selectbox("OverTime", ["Yes", "No"])
            num_companies_worked = st.number_input("Num. Companies Worked", 0, 9, 1)

        st.markdown('<h2 class="section-title">🎓 Education</h2>', unsafe_allow_html=True)
        e1, e2 = st.columns(2)
        with e1:
            education = st.selectbox(
                "Education Level", [1, 2, 3, 4, 5],
                format_func=lambda x: {1: "1 - Below College", 2: "2 - College", 3: "3 - Bachelor",
                                        4: "4 - Master", 5: "5 - Doctor"}[x]
            )
        with e2:
            education_field = st.selectbox("Education Field", [
                "Life Sciences", "Other", "Medical", "Marketing", "Technical Degree", "Human Resources"
            ])

        st.markdown('<h2 class="section-title">💰 Compensation</h2>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            monthly_income = st.number_input("Monthly Income ($)", 1009, 19999, 5000, step=100)
        with c2:
            daily_rate = st.number_input("Daily Rate", 102, 1499, 800)
        with c3:
            hourly_rate = st.number_input("Hourly Rate", 30, 100, 65)
        with c4:
            monthly_rate = st.number_input("Monthly Rate", 2094, 26999, 14000, step=100)

        c5, c6 = st.columns(2)
        with c5:
            percent_salary_hike = st.slider("Percent Salary Hike (%)", 11, 25, 15)
        with c6:
            stock_option_level = st.slider("Stock Option Level", 0, 3, 1)

        st.markdown('<h2 class="section-title">📅 Experience & Tenure</h2>', unsafe_allow_html=True)
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            total_working_years = st.number_input("Total Working Years", 0, 40, 8)
        with t2:
            years_at_company = st.number_input("Years At Company", 0, 40, 5)
        with t3:
            years_in_current_role = st.number_input("Years In Current Role", 0, 18, 3)
        with t4:
            years_with_curr_manager = st.number_input("Years With Current Manager", 0, 17, 3)

        t5, t6 = st.columns(2)
        with t5:
            years_since_last_promotion = st.number_input("Years Since Last Promotion", 0, 15, 1)
        with t6:
            training_times_last_year = st.slider("Training Times Last Year", 0, 6, 2)

        st.markdown('<h2 class="section-title">😊 Satisfaction & Performance</h2>', unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        with s1:
            job_satisfaction = st.select_slider("Job Satisfaction", [1, 2, 3, 4], value=3)
            environment_satisfaction = st.select_slider("Environment Satisfaction", [1, 2, 3, 4], value=3)
        with s2:
            relationship_satisfaction = st.select_slider("Relationship Satisfaction", [1, 2, 3, 4], value=3)
            job_involvement = st.select_slider("Job Involvement", [1, 2, 3, 4], value=3)
        with s3:
            work_life_balance = st.select_slider("Work Life Balance", [1, 2, 3, 4], value=3)
            performance_rating = st.select_slider("Performance Rating", [3, 4], value=3)

        st.write("")
        submitted = st.form_submit_button("🚀  Predict Attrition Risk")

    if submitted:
        input_dict = {
            "Age": age,
            "BusinessTravel": business_travel,
            "DailyRate": daily_rate,
            "Department": department,
            "DistanceFromHome": distance_from_home,
            "Education": education,
            "EducationField": education_field,
            "EmployeeCount": FIXED_COLS["EmployeeCount"],
            "EmployeeNumber": 1000,
            "EnvironmentSatisfaction": environment_satisfaction,
            "Gender": gender,
            "HourlyRate": hourly_rate,
            "JobInvolvement": job_involvement,
            "JobLevel": job_level,
            "JobRole": job_role,
            "JobSatisfaction": job_satisfaction,
            "MaritalStatus": marital_status,
            "MonthlyIncome": monthly_income,
            "MonthlyRate": monthly_rate,
            "NumCompaniesWorked": num_companies_worked,
            "Over18": FIXED_COLS["Over18"],
            "OverTime": over_time,
            "PercentSalaryHike": percent_salary_hike,
            "PerformanceRating": performance_rating,
            "RelationshipSatisfaction": relationship_satisfaction,
            "StandardHours": FIXED_COLS["StandardHours"],
            "StockOptionLevel": stock_option_level,
            "TotalWorkingYears": total_working_years,
            "TrainingTimesLastYear": training_times_last_year,
            "WorkLifeBalance": work_life_balance,
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_current_role,
            "YearsSinceLastPromotion": years_since_last_promotion,
            "YearsWithCurrManager": years_with_curr_manager,
        }

        input_df = pd.DataFrame([input_dict])[FEATURE_ORDER]

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]  # probability of "Yes" (attrition)

        st.write("")
        result_col, gauge_col = st.columns([1, 1])

        with result_col:
            if pred == 1:
                st.markdown(f"""
                <div class="result-box risk-high">
                    <h2>⚠️ High Attrition Risk</h2>
                    <p>Model predicts this employee is LIKELY to leave the company.</p>
                    <p style="font-size:2.2rem; font-weight:800; margin-top:14px;">{prob*100:.1f}%</p>
                    <p>Probability of Attrition</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-box risk-low">
                    <h2>✅ Low Attrition Risk</h2>
                    <p>Model predicts this employee is LIKELY to stay with the company.</p>
                    <p style="font-size:2.2rem; font-weight:800; margin-top:14px;">{prob*100:.1f}%</p>
                    <p>Probability of Attrition</p>
                </div>
                """, unsafe_allow_html=True)

        with gauge_col:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={'suffix': "%", 'font': {'color': '#eae7fb', 'size': 40}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#eae7fb'},
                    'bar': {'color': "#ff5e9c"},
                    'bgcolor': "#2a2450",
                    'steps': [
                        {'range': [0, 30], 'color': '#1f6b4f'},
                        {'range': [30, 60], 'color': '#8a6d1f'},
                        {'range': [60, 100], 'color': '#7a2e2e'},
                    ],
                    'threshold': {
                        'line': {'color': "#eae7fb", 'width': 4},
                        'thickness': 0.8,
                        'value': prob * 100
                    }
                }
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font={'color': "#eae7fb"},
                height=300,
                margin=dict(l=20, r=20, t=30, b=10)
            )
            st.plotly_chart(fig, use_container_width=True)

        # Recommendations
        st.markdown('<h2 class="section-title">💡 Suggested Actions</h2>', unsafe_allow_html=True)
        tips = []
        if over_time == "Yes":
            tips.append("Excessive overtime can increase burnout risk for this employee — consider reviewing their workload.")
        if job_satisfaction <= 2:
            tips.append("Job satisfaction is low — discuss role fit and career growth opportunities.")
        if work_life_balance <= 2:
            tips.append("Work-life balance is a concern — consider offering flexible working options.")
        if years_since_last_promotion >= 4:
            tips.append("The employee hasn't been promoted in a while — discuss a career progression plan.")
        if monthly_income < 3000:
            tips.append("Compensation may be below the industry average — consider a salary benchmarking review.")
        if not tips:
            tips.append("No major red flags found — maintain engagement through regular check-ins.")

        st.markdown(f"""
        <div class="glass-card">
        <ul>
        {''.join(f'<li>{t}</li>' for t in tips)}
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<p class="footer-note">Predictions are based on historical patterns and should support — not replace — human HR judgement.</p>', unsafe_allow_html=True)