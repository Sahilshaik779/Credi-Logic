import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import requests
import toml
import os
import matplotlib.pyplot as plt
import tempfile
from datetime import datetime
from fpdf import FPDF

# --- 1. System Configuration & Professional Theming ---
st.set_page_config(page_title="CrediLogic | Risk Systems", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@800&display=swap');
    
    .main { background-color: #ffffff; }
    
    .main-title { 
        font-family: 'Inter', sans-serif;
        font-size: 50px !important; 
        font-weight: 800 !important; 
        color: #002e5d !important; 
        line-height: 0.9 !important;
        margin-bottom: 5px !important; 
        letter-spacing: -3px !important;
    }
    
    .sub-title { 
        font-size: 18px; 
        color: #666; 
        margin-bottom: 45px; 
        letter-spacing: 2.5px; 
        text-transform: uppercase; 
        font-weight: 400; 
    }
    
    .section-header { 
        border-bottom: 2px solid #002e5d; 
        padding-bottom: 10px; 
        margin-top: 35px; 
        font-weight: 700; 
        color: #002e5d; 
        font-size: 22px; 
    }
    
    .market-pulse { 
        padding: 22px; 
        background-color: #f8f9fb; 
        border-radius: 8px; 
        border: 1px solid #e1e4e8; 
        text-align: center; 
    }
    
    .usp-card { 
        padding: 15px; 
        border: 1px solid #eee; 
        border-radius: 4px; 
        background-color: #fafafa; 
        margin-bottom: 12px; 
        font-size: 14px; 
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. Secure Asset & Macro Retrieval ---
@st.cache_resource
def load_system_assets():
    lgbm = joblib.load('models/lgbm_model.pkl')
    xgb_m = joblib.load('models/xgb_model.pkl')
    features = joblib.load('models/golden_features.pkl')
    df = pd.read_pickle("data/processed/train_engineered.pkl") 
    return lgbm, xgb_m, features, df

def get_live_macro_data():
    try:
        secrets_path = "secrets.toml"
        if os.path.exists(secrets_path):
            secrets = toml.load(secrets_path)
            api_key = secrets["FRED_API_KEY"]
        else:
            api_key = st.secrets["FRED_API_KEY"]
            
        url = f"https://api.stlouisfed.org/fred/series/observations?series_id=FEDFUNDS&api_key={api_key}&file_type=json&sort_order=desc&limit=1"
        response = requests.get(url, timeout=5)
        return float(response.json()['observations'][0]['value'])
    except Exception:
        return 3.64

lgbm, xgb_m, golden_features, df = load_system_assets()
current_rate = get_live_macro_data()

# --- 3. Sidebar: Control Interface ---
st.sidebar.header("System Controls")
selected_id = st.sidebar.selectbox("Authenticate Candidate ID", [None] + list(df['SK_ID_CURR'].unique()))

st.sidebar.divider()
st.sidebar.markdown("### CrediLogic Core USPs")
st.sidebar.markdown("""
<div class="usp-card"><strong>Stacking Ensemble Integration</strong><br>55/45 blend of LGBM and XGBoost.</div>
<div class="usp-card"><strong>Adaptive Macro Scaling</strong><br>Real-time safety limit adjustments.</div>
<div class="usp-card"><strong>Deterministic Explainability</strong><br>SHAP-driven transparency.</div>
<div class="usp-card"><strong>Prescriptive Engine</strong><br>Automated PDF compliance reports.</div>
""", unsafe_allow_html=True)

# --- 4. Main Page Header & Market Pulse ---
st.markdown('<p class="main-title">CrediLogic</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Advanced Risk Assessment & Underwriting Engine</p>', unsafe_allow_html=True)

m_col1, m_col2, m_col3 = st.columns(3)
with m_col1:
    st.markdown(f'<div class="market-pulse"><strong>Federal Funds Rate</strong><br><span style="font-size:26px; color:#002e5d;">{current_rate}%</span></div>', unsafe_allow_html=True)
with m_col2:
    status = "Restrictive" if current_rate > 5.0 else "Accommodative"
    st.markdown(f'<div class="market-pulse"><strong>Market Status</strong><br><span style="font-size:26px; color:#002e5d;">{status}</span></div>', unsafe_allow_html=True)
with m_col3:
    st.markdown(f'<div class="market-pulse"><strong>Cycle Date</strong><br><span style="font-size:26px; color:#002e5d;">{datetime.now().strftime("%B %Y")}</span></div>', unsafe_allow_html=True)

# --- 5. PDF Generation Engine ---
def generate_adverse_action_pdf(app_id, app_data, prob, thresh, sim_success, target_c, target_a, best_score):
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "CREDILOGIC SYSTEM: ADVERSE ACTION & ECONOMIC REPORT", ln=True, align="C")
    pdf.set_font("Arial", '', 10)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Applicant ID: {app_id}", ln=True, align="C")
    pdf.cell(0, 6, f"Macro Environment: {current_rate}% (Threshold Penalty: {'Active' if current_rate > 5.0 else 'Inactive'})", ln=True, align="C")
    pdf.ln(10)
    
    # Section 1
    pdf.set_font("Arial", 'B', 12)
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(0, 8, " 1. INITIAL APPLICATION DETAILS", ln=True, fill=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 6, f" Total Income:         ${app_data['AMT_INCOME_TOTAL']:,.2f}", ln=True)
    pdf.cell(0, 6, f" Requested Principal:  ${app_data['AMT_CREDIT']:,.2f}", ln=True)
    pdf.cell(0, 6, f" Target Annuity:       ${app_data['AMT_ANNUITY']:,.2f}", ln=True)
    pdf.ln(5)
    
    # Section 2
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, " 2. ECONOMIC RATIOS & CAPACITY CALCULATIONS", ln=True, fill=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 6, f" Credit-to-Income (Leverage): {app_data['CREDIT_INCOME_RATIO']:.2f}x", ln=True)
    pdf.cell(0, 6, f" Annuity-to-Income (Liquidity): {(app_data['ANNUITY_INCOME_RATIO'] * 100):.1f}%", ln=True)
    pdf.ln(5)
    
    # Section 3
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, " 3. ALGORITHMIC RISK ASSESSMENT", ln=True, fill=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 6, f" Ensemble Default Probability: {prob:.4f}", ln=True)
    pdf.cell(0, 6, f" Maximum Allowable Risk (Threshold): {thresh:.4f}", ln=True)
    pdf.cell(0, 6, f" Status: REJECTED (Variance: +{(prob - thresh):.4f})", ln=True)
    pdf.ln(5)
    
    # Section 4
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, " 4. OPTIMIZATION ENGINE RESULTS (COUNTER-OFFER ANALYSIS)", ln=True, fill=True)
    pdf.set_font("Arial", '', 11)
    if sim_success:
        pdf.multi_cell(0, 6, "The CrediLogic engine identified a viable restructuring path. To fall within acceptable risk tolerances, the applicant must agree to the following terms:")
        pdf.cell(0, 6, f" - Reduce Requested Principal to: ${target_c:,.2f}", ln=True)
        pdf.cell(0, 6, f" - Target Max Monthly Payment: ${target_a:,.2f}", ln=True)
        pdf.cell(0, 6, f" - Projected Risk Score Post-Restructure: {best_score:.4f}", ln=True)
    else:
        pdf.multi_cell(0, 6, "The CrediLogic engine simulated 10 separate loan restructuring scenarios, reducing the principal in 5% increments up to a maximum 50% reduction.")
        pdf.cell(0, 6, f" Lowest Achieved Risk Score: {best_score:.4f}", ln=True)
        pdf.multi_cell(0, 6, "\nConclusion: Restructuring loan volume is insufficient to offset core stability deficits. Modifying the loan size does not mitigate the underlying probability of default.")
    pdf.ln(5)
    
    # Section 5
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, " 5. REGULATORY & ADVERSE ACTION CITATIONS", ln=True, fill=True)
    pdf.set_font("Arial", '', 11)
    pdf.multi_cell(0, 6, "* CITATION A (Systematic Risk Exceeded): The applicant's blended risk score exceeds the bank's current risk appetite for this macroeconomic cycle.")
    if not sim_success:
        pdf.multi_cell(0, 6, "* CITATION B (Structural Ineligibility): Simulated volume reductions failed to bridge the risk gap, indicating baseline profile instability independent of loan size.")
    else:
        pdf.multi_cell(0, 6, "* ACTION: Issue conditional approval based strictly on the restructured terms outlined in Section 4.")
    
    # Write to temp file and return bytes
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        pdf.output(tmp.name)
        with open(tmp.name, "rb") as f:
            pdf_bytes = f.read()
    os.remove(tmp.name)
    return pdf_bytes

# --- 6. Core Application Logic ---
if selected_id is None:
    st.info("System Ready. Select a Candidate ID from the sidebar to begin.")
else:
    applicant = df[df['SK_ID_CURR'] == selected_id].iloc[0].copy()
    
    st.markdown('<p class="section-header">Applicant Data Disclosure</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("**Primary Financials**")
        st.write(f"Income: `${applicant['AMT_INCOME_TOTAL']:,.2f}`")
        st.write(f"Credit: `${applicant['AMT_CREDIT']:,.2f}`")
    with col2:
        st.write("**Risk Indicators**")
        st.write(f"Credit-to-Income: `{applicant['CREDIT_INCOME_RATIO']:.3f}`")
        st.write(f"Annuity-to-Income: `{applicant['ANNUITY_INCOME_RATIO']:.3f}`")
    with col3:
        st.write("**Stability Metrics**")
        st.write(f"Employment: `{applicant['EMPLOYMENT_YEARS']:.1f} Years`")
        st.write(f"Age: `{applicant['AGE_YEARS']:.1f} Years`")

    st.markdown('<p class="section-header">Decision Engine Analysis</p>', unsafe_allow_html=True)
    
    input_vector = applicant[golden_features].values.reshape(1, -1).copy()
    
    p_lgbm = lgbm.predict_proba(input_vector)[:, 1][0]
    p_xgb = xgb_m.predict_proba(input_vector)[:, 1][0]
    final_prob = (p_lgbm * 0.55) + (p_xgb * 0.45)
    
    def calc_adaptive_threshold(row, rate):
        if row['ANNUITY_INCOME_RATIO'] > 0.18 or row['CREDIT_INCOME_RATIO'] > 6.5:
            base = 0.08
        elif row['ANNUITY_INCOME_RATIO'] < 0.06 and row['EMPLOYMENT_YEARS'] > 10:
            base = 0.15
        else:
            base = 0.11
        return round(base * 0.85, 3) if rate > 5.0 else base

    threshold = calc_adaptive_threshold(applicant, current_rate)
    
    r1, r2, r3 = st.columns(3)
    with r1:
        st.metric("Default Probability", f"{final_prob*100:.2f}%")
    with r2:
        st.metric("Adaptive Safety Limit", f"{threshold}", delta="-15% Macro Shift" if current_rate > 5.0 else None, delta_color="inverse")
    with r3:
        if final_prob >= threshold:
            st.error("DECISION: REJECTED")
        else:
            st.success("DECISION: APPROVED")

    # --- 7. Automated Prescriptive Engine & PDF Generation ---
    if final_prob >= threshold:
        st.markdown('<p class="section-header">Adverse Action & Compliance</p>', unsafe_allow_html=True)
        st.info("The application has been structurally declined. The Prescriptive Engine has calculated alternative restructure paths and generated a compliance-ready PDF.")
        
        sim_success = False
        target_credit = 0
        target_annuity = 0
        best_sim_score = final_prob
        target_score = 0
        
        # Background Simulation Loop
        for reduction in np.arange(0.05, 0.55, 0.05):
            sim_app = applicant.copy()
            sim_app['AMT_CREDIT'] = applicant['AMT_CREDIT'] * (1 - reduction)
            sim_app['AMT_ANNUITY'] = applicant['AMT_ANNUITY'] * (1 - reduction)
            sim_app['CREDIT_INCOME_RATIO'] = sim_app['AMT_CREDIT'] / sim_app['AMT_INCOME_TOTAL']
            sim_app['ANNUITY_INCOME_RATIO'] = sim_app['AMT_ANNUITY'] / sim_app['AMT_INCOME_TOTAL']
            
            sim_vec = sim_app[golden_features].values.reshape(1, -1)
            sim_score = (lgbm.predict_proba(sim_vec)[:, 1][0] * 0.55) + (xgb_m.predict_proba(sim_vec)[:, 1][0] * 0.45)
            
            if sim_score < best_sim_score:
                best_sim_score = sim_score
            
            if sim_score < threshold:
                sim_success = True
                target_credit = sim_app['AMT_CREDIT']
                target_annuity = sim_app['AMT_ANNUITY']
                target_score = sim_score
                break
                
        # Generate the PDF Data
        pdf_data = generate_adverse_action_pdf(
            selected_id, applicant, final_prob, threshold, 
            sim_success, target_credit, target_annuity, target_score if sim_success else best_sim_score
        )

        # Clean Download Button (No UI Text Wall)
        st.download_button(
            label="📄 Download Official Adverse Action Report (PDF)",
            data=pdf_data,
            file_name=f"CrediLogic_Report_{selected_id}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )

    # --- 8. SHAP Feature Attribution ---
    st.markdown('<p class="section-header">Deterministic Feature Attribution (SHAP)</p>', unsafe_allow_html=True)
    st.caption("Visualizing the internal drivers pushing the applicant's score higher (Red/Risk) or lower (Blue/Stability).")
    
    explainer = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(input_vector)
    
    try:
        if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1:
            base_val = explainer.expected_value[1]
            plot_vals = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        else:
            base_val = explainer.expected_value
            plot_vals = shap_values[0] if len(shap_values.shape) > 1 else shap_values
    except Exception:
        base_val = explainer.expected_value
        plot_vals = shap_values

    fig, ax = plt.subplots(figsize=(12, 5))
    shap.waterfall_plot(shap.Explanation(values=plot_vals, base_values=base_val, data=input_vector[0], feature_names=golden_features), max_display=10, show=False)
    st.pyplot(fig)

# Final business metrics
st.sidebar.divider()
st.sidebar.caption(f"© 2026 CrediLogic | Accuracy: 78.41% | Recall: 76.27%")