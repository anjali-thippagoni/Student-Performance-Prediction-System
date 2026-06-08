import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Set page config at the very beginning
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Helper function to load custom CSS
def load_css(css_file):
    if os.path.exists(css_file):
        with open(css_file, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("Custom CSS file not found. Using default Streamlit styles.")

# Define paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(CURRENT_DIR, 'assets', 'custom.css')
MODEL_PATH = os.path.join(CURRENT_DIR, 'model.pkl')
DATASET_PATH = os.path.join(CURRENT_DIR, 'dataset.csv')
HISTORY_PATH = os.path.join(CURRENT_DIR, 'assets', 'prediction_history.csv')

# Load CSS
load_css(CSS_PATH)

# Ensure assets directory exists
os.makedirs(os.path.join(CURRENT_DIR, 'assets'), exist_ok=True)

# Cache model loader
@st.cache_resource
def load_prediction_model(model_path):
    if not os.path.exists(model_path):
        return None
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data

# Cache dataset loader
@st.cache_data
def load_dataset(dataset_path):
    if not os.path.exists(dataset_path):
        return None
    return pd.read_csv(dataset_path)

model_data = load_prediction_model(MODEL_PATH)
df = load_dataset(DATASET_PATH)

# Function to save prediction history
def save_prediction(input_data, prediction):
    history_row = {
        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Study Hours/Day': input_data['Study_Hours'],
        'Attendance %': input_data['Attendance_Percentage'],
        'Previous Exam Score': input_data['Previous_Exam_Score'],
        'Assignments Completed': input_data['Assignments_Completed'],
        'Participation Score': input_data['Participation_Score'],
        'Extracurricular Activities': 'Yes' if input_data['Extracurricular_Activities'] == 1 else 'No',
        'Predicted Score': round(prediction, 1)
    }
    
    new_df = pd.DataFrame([history_row])
    
    if os.path.exists(HISTORY_PATH):
        try:
            history_df = pd.read_csv(HISTORY_PATH)
            history_df = pd.concat([new_df, history_df], ignore_index=True)
        except Exception:
            history_df = new_df
    else:
        history_df = new_df
        
    history_df.to_csv(HISTORY_PATH, index=False)

# Get performance grade
def get_performance_grade(score):
    if score >= 85:
        return "Excellent", "alert-premium-success"
    elif score >= 70:
        return "Good", "alert-premium-info"
    elif score >= 50:
        return "Average", "alert-premium-warning"
    else:
        return "Needs Improvement", "alert-premium-danger"

# Generate suggestions based on input parameters
def generate_recommendations(study_hours, attendance, assignments, participation):
    recs = []
    
    if study_hours < 5.0:
        recs.append({
            "title": "📚 Increase Study Hours",
            "text": "Your study hours are lower than the recommended 5 hours daily. Try to establish a consistent daily study routine to reinforce complex concepts.",
            "type": "warning"
        })
        
    if attendance < 85.0:
        recs.append({
            "title": "🏫 Attend Classes Regularly",
            "text": "Your classroom attendance is below 85%. Missing classes leads to gaps in foundation. Prioritize attending lectures and participating in active discussions.",
            "type": "warning"
        })
        
    if assignments < 8:
        recs.append({
            "title": "📝 Focus on Assignments",
            "text": f"You completed only {assignments} out of 10 assignments. Homework and class assignments are critical for hands-on learning. Aim to submit all assignments on time.",
            "type": "warning"
        })
        
    if participation < 6:
        recs.append({
            "title": "🙋 Active Classroom Engagement",
            "text": f"Your participation score is {participation}/10. Engaging in Q&A sessions and group work helps strengthen comprehension and conceptual clarity.",
            "type": "info"
        })
        
    if not recs:
        recs.append({
            "title": "🌟 Keep Up the Outstanding Work!",
            "text": "The student exhibits strong study habits, perfect assignment scores, and excellent attendance. Maintain this outstanding dedication!",
            "type": "success"
        })
        
    return recs

# Function to generate PDF
def build_pdf_report(inputs, prediction, grade, recommendations):
    try:
        from fpdf import FPDF
    except ImportError:
        return None
        
    class PDF(FPDF):
        def header(self):
            # Banner color background
            self.set_fill_color(79, 70, 229) # Indigo
            self.rect(0, 0, 210, 40, 'F')
            
            # Title
            self.set_text_color(255, 255, 255)
            self.set_font('Helvetica', 'B', 22)
            self.cell(0, 20, 'Student Performance Report', align='C', ln=True)
            self.ln(10)
            
        def footer(self):
            self.set_y(-15)
            self.set_font('Helvetica', 'I', 8)
            self.set_text_color(148, 163, 184)
            self.cell(0, 10, f'Student Performance Prediction System | Page {self.page_no()}', align='C')

    pdf = PDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Space after header
    pdf.ln(10)
    
    # Metadata Block
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 5, f"Report Generated On: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align='R')
    pdf.ln(5)
    
    # Section 1: Executive Summary Card
    pdf.set_fill_color(248, 250, 252) # light gray background
    pdf.rect(10, 50, 190, 45, 'F')
    
    pdf.set_y(55)
    pdf.set_x(15)
    pdf.set_font('Helvetica', 'B', 16)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "PREDICTION OUTCOME", ln=True)
    
    pdf.set_x(15)
    pdf.set_font('Helvetica', 'B', 28)
    pdf.set_text_color(79, 70, 229)
    pdf.cell(100, 15, f"{prediction:.1f} / 100", ln=False)
    
    pdf.set_font('Helvetica', 'B', 16)
    if grade == "Excellent":
        pdf.set_text_color(22, 101, 52) # Green
    elif grade == "Good":
        pdf.set_text_color(3, 105, 161) # Blue
    elif grade == "Average":
        pdf.set_text_color(217, 119, 6) # Orange
    else:
        pdf.set_text_color(185, 28, 28) # Red
    pdf.cell(0, 15, f"Category: {grade}", ln=True, align='R')
    
    pdf.ln(15)
    
    # Section 2: Input Parameters
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "Student Performance Indicators", ln=True)
    
    # Line divider
    pdf.set_draw_color(226, 232, 240)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    # Table layout
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(71, 85, 105)
    
    pdf.cell(95, 8, " Indicator", border=1, fill=True)
    pdf.cell(95, 8, " Value", border=1, fill=True, ln=True)
    
    pdf.set_font('Helvetica', '', 11)
    pdf.set_text_color(30, 41, 59)
    
    metrics = [
        ("Daily Study Hours", f"{inputs['Study_Hours']} hrs"),
        ("Attendance Percentage", f"{inputs['Attendance_Percentage']}%"),
        ("Previous Exam Score", f"{inputs['Previous_Exam_Score']}/100"),
        ("Assignments Completed", f"{inputs['Assignments_Completed']}/10"),
        ("Participation Score", f"{inputs['Participation_Score']}/10"),
        ("Extracurricular Activities", "Yes" if inputs['Extracurricular_Activities'] == 1 else "No")
    ]
    
    for metric, val in metrics:
        pdf.cell(95, 8, f" {metric}", border=1)
        pdf.cell(95, 8, f" {val}", border=1, ln=True)
        
    pdf.ln(12)
    
    # Section 3: Recommendations
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "Actionable Improvement Recommendations", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    for r in recommendations:
        pdf.set_font('Helvetica', 'B', 11)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(0, 6, f"{r['title']}", ln=True)
        
        pdf.set_font('Helvetica', '', 10)
        pdf.set_text_color(71, 85, 105)
        pdf.multi_cell(0, 5, f"{r['text']}")
        pdf.ln(2)
        
    # Standard output to bytes
    return pdf.output()

# Application Sidebar Layout
with st.sidebar:
    st.markdown('<div style="text-align: center; margin-bottom: 20px;">', unsafe_allow_html=True)
    st.markdown('<h2 style="margin: 0; color: #4f46e5;">🎓 Student Performance</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color: #64748b; font-size: 0.9rem;">Predictive Analytics System</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    menu = st.radio(
        "Navigation Menu",
        ["🔮 Predict Score", "📊 Data Analytics (EDA)", "📜 Prediction History"]
    )
    
    st.markdown("---")
    
    # Model Status
    st.markdown("### Model Information")
    if model_data:
        st.success(f"🤖 Loaded: {model_data['model_name']}")
        st.markdown("**Features Trained:**")
        for f in model_data['features']:
            st.markdown(f"- `{f}`")
    else:
        st.error("❌ Model not found! Please run train_model.py to generate model.pkl.")

# ================= TAB 1: PREDICTOR =================
if menu == "🔮 Predict Score":
    st.markdown('<h1 class="title-gradient">Student Score Predictor</h1>', unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 1.1rem;'>Enter student academic and engagement parameters below to predict their final exam score instantly.</p>", unsafe_allow_html=True)
    
    if not model_data:
        st.warning("⚠️ Model pipeline is not loaded. Please train the model first by running `python train_model.py` in your terminal.")
    else:
        # Form layout
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("📝 Input Academic Parameters")
            
            study_hours = st.slider("Daily Study Hours", 0.0, 10.0, 5.0, 0.5, help="Average hours a student spends studying in a day.")
            attendance = st.slider("Attendance Percentage", 50.0, 100.0, 85.0, 0.5, help="Student attendance rate at school.")
            prev_score = st.slider("Previous Exam Score", 30, 100, 70, 1, help="Student score in the previous midterm/term exam.")
            assignments = st.slider("Assignments Completed (out of 10)", 0, 10, 8, 1, help="Number of course assignments completed and submitted.")
            participation = st.slider("Participation Score (1 to 10)", 1, 10, 6, 1, help="Teacher evaluation of student's class participation and focus.")
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"], help="Is the student actively involved in sports, music, clubs, etc.?")
            
            extracurricular_num = 1 if extracurricular == "Yes" else 0
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            predict_btn = st.button("🔮 Predict Performance Score")
            
        with col2:
            if predict_btn or 'prediction' in st.session_state:
                # Compile input dictionary
                input_vals = {
                    'Study_Hours': study_hours,
                    'Attendance_Percentage': attendance,
                    'Previous_Exam_Score': prev_score,
                    'Assignments_Completed': assignments,
                    'Participation_Score': participation,
                    'Extracurricular_Activities': extracurricular_num
                }
                
                # Create df
                input_df = pd.DataFrame([input_vals])
                
                # Perform prediction
                pipeline = model_data['pipeline']
                pred_raw = pipeline.predict(input_df)[0]
                prediction = float(np.clip(pred_raw, 0.0, 100.0))
                
                # Save session state to persist through download click
                st.session_state['prediction'] = prediction
                st.session_state['input_vals'] = input_vals
                
                # Save prediction to history file
                if predict_btn:
                    save_prediction(input_vals, prediction)
                
                # Fetch Grade
                grade, alert_class = get_performance_grade(prediction)
                
                # Card 1: Prediction Score Gauge
                st.markdown(f"""
                <div class="metric-card" style="text-align: center;">
                    <span class="metric-label">Predicted Exam Score</span>
                    <div class="metric-val">{prediction:.1f} %</div>
                    <div class="alert-premium {alert_class}">
                        Performance Level: <strong>{grade}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Visual Gauge using Plotly
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prediction,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Score Scale Indicator", 'font': {'size': 16, 'color': '#64748b'}},
                    gauge = {
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                        'bar': {'color': "#4f46e5"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "#cbd5e1",
                        'steps': [
                            {'range': [0, 50], 'color': '#fee2e2'}, # red
                            {'range': [50, 70], 'color': '#fef3c7'}, # yellow
                            {'range': [70, 85], 'color': '#e0f2fe'}, # blue
                            {'range': [85, 100], 'color': '#dcfce7'}  # green
                        ],
                    }
                ))
                fig.update_layout(height=200, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
                
                # Card 2: Suggestions & Insights
                st.markdown("<h3 class='section-header'>📊 Personalized Action Plan</h3>", unsafe_allow_html=True)
                recommendations = generate_recommendations(study_hours, attendance, assignments, participation)
                
                for r in recommendations:
                    st.markdown(f"""
                    <div class="recommendation-card">
                        <div class="recommendation-title">{r['title']}</div>
                        <div class="recommendation-text">{r['text']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # PDF Generation and download
                st.markdown("<br>", unsafe_allow_html=True)
                
                pdf_bytes = build_pdf_report(input_vals, prediction, grade, recommendations)
                
                if pdf_bytes is not None:
                    st.download_button(
                        label="📥 Download Detailed PDF Report",
                        data=bytes(pdf_bytes),
                        file_name=f"student_performance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf"
                    )
                else:
                    st.info("💡 PDF download library is not installed or has issues. Ensure fpdf2 is in requirements.txt.")
            else:
                st.info("👈 Enter values and click 'Predict Performance Score' to see results.")

# ================= TAB 2: DATA ANALYTICS =================
elif menu == "📊 Data Analytics (EDA)":
    st.markdown('<h1 class="title-gradient">Exploratory Data Analysis</h1>', unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 1.1rem;'>Investigate correlations, data distributions, and feature importance within the student dataset.</p>", unsafe_allow_html=True)
    
    if df is None:
        st.warning("⚠️ No dataset file found (`dataset.csv`). Please make sure dataset.csv is in the workspace directory.")
    else:
        # Layout metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Students Enrolled", f"{df.shape[0]}")
        col2.metric("Average Final Score", f"{df['Final_Score'].mean():.1f}%")
        col3.metric("Average Study Hours/Day", f"{df['Study_Hours'].mean():.1f} hrs")
        col4.metric("Average Attendance", f"{df['Attendance_Percentage'].mean():.1f}%")
        
        st.markdown("<h3 class='section-header'>Dataset Overview</h3>", unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True)
        
        tab_viz1, tab_viz2, tab_viz3 = st.tabs(["🔥 Correlation & Importance", "📈 Trend Analysis", "📊 Distributions"])
        
        with tab_viz1:
            col_heatmap, col_importance = st.columns(2)
            
            with col_heatmap:
                st.markdown("##### Feature Correlation Heatmap")
                # Drop non-numeric for correlation
                numeric_df = df.copy()
                if 'Extracurricular_Activities' in numeric_df.columns:
                    numeric_df['Extracurricular_Activities'] = numeric_df['Extracurricular_Activities'].map({'Yes': 1, 'No': 0})
                
                # Impute nulls for EDA calculation
                numeric_df = numeric_df.fillna(numeric_df.median())
                corr = numeric_df.corr()
                
                fig_corr = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="RdBu",
                    zmin=-1, zmax=1,
                    labels=dict(color="Correlation Coefficient")
                )
                fig_corr.update_layout(margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_corr, use_container_width=True)
                
            with col_importance:
                st.markdown("##### Model Feature Importance")
                if model_data:
                    trained_model = model_data['pipeline'].named_steps['regressor']
                    features = model_data['features']
                    
                    if hasattr(trained_model, 'feature_importances_'):
                        importances = trained_model.feature_importances_
                    elif hasattr(trained_model, 'coef_'):
                        importances = np.abs(trained_model.coef_)
                    else:
                        importances = np.ones(len(features)) / len(features)
                        
                    feat_imp_df = pd.DataFrame({
                        'Feature': [f.replace('_', ' ') for f in features],
                        'Importance': importances
                    }).sort_values(by='Importance', ascending=True)
                    
                    fig_imp = px.bar(
                        feat_imp_df,
                        x='Importance',
                        y='Feature',
                        orientation='h',
                        color='Importance',
                        color_continuous_scale="Viridis",
                    )
                    fig_imp.update_layout(margin=dict(l=10, r=10, t=10, b=10))
                    st.plotly_chart(fig_imp, use_container_width=True)
                else:
                    st.info("Train the model to see feature importances.")
                    
        with tab_viz2:
            col_trend1, col_trend2 = st.columns(2)
            
            with col_trend1:
                st.markdown("##### Study Hours vs Final Score")
                fig_trend1 = px.scatter(
                    df.dropna(subset=['Study_Hours', 'Final_Score']),
                    x='Study_Hours',
                    y='Final_Score',
                    trendline='ols',
                    opacity=0.6,
                    color='Final_Score',
                    color_continuous_scale="Plasma",
                    labels={'Study_Hours': 'Daily Study Hours', 'Final_Score': 'Final Score (%)'}
                )
                st.plotly_chart(fig_trend1, use_container_width=True)
                
            with col_trend2:
                st.markdown("##### Attendance vs Final Score")
                fig_trend2 = px.scatter(
                    df.dropna(subset=['Attendance_Percentage', 'Final_Score']),
                    x='Attendance_Percentage',
                    y='Final_Score',
                    trendline='ols',
                    opacity=0.6,
                    color='Final_Score',
                    color_continuous_scale="Plasma",
                    labels={'Attendance_Percentage': 'Attendance Rate (%)', 'Final_Score': 'Final Score (%)'}
                )
                st.plotly_chart(fig_trend2, use_container_width=True)
                
        with tab_viz3:
            col_dist1, col_dist2 = st.columns(2)
            
            with col_dist1:
                st.markdown("##### Distribution of Final Scores")
                fig_dist1 = px.histogram(
                    df,
                    x='Final_Score',
                    nbins=20,
                    color_discrete_sequence=['#4f46e5'],
                    marginal='rug',
                    labels={'Final_Score': 'Final Score (%)'}
                )
                st.plotly_chart(fig_dist1, use_container_width=True)
                
            with col_dist2:
                st.markdown("##### Previous vs Final Scores Comparison")
                fig_dist2 = px.scatter(
                    df.dropna(subset=['Previous_Exam_Score', 'Final_Score']),
                    x='Previous_Exam_Score',
                    y='Final_Score',
                    color='Assignments_Completed',
                    size='Study_Hours',
                    hover_data=['Participation_Score'],
                    labels={'Previous_Exam_Score': 'Previous Exam Score (%)', 'Final_Score': 'Final Score (%)', 'Assignments_Completed': 'Assignments Done'}
                )
                st.plotly_chart(fig_dist2, use_container_width=True)

# ================= TAB 3: HISTORY =================
elif menu == "📜 Prediction History":
    st.markdown('<h1 class="title-gradient">Prediction Logs & History</h1>', unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 1.1rem;'>View or export prediction queries that have been run in this workspace session.</p>", unsafe_allow_html=True)
    
    if os.path.exists(HISTORY_PATH):
        try:
            history_df = pd.read_csv(HISTORY_PATH)
            
            # Action controls
            col_h1, col_h2 = st.columns([4, 1])
            with col_h2:
                clear_history = st.button("🚨 Clear History Logs")
                if clear_history:
                    os.remove(HISTORY_PATH)
                    st.success("Prediction history deleted successfully! Refreshing...")
                    st.rerun()
                    
            st.dataframe(history_df, use_container_width=True)
            
            # Export CSV button
            csv_data = history_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Logs as CSV",
                data=csv_data,
                file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Error reading history logs: {e}")
    else:
        st.info("ℹ️ No predictions recorded yet. Run predictions in the '🔮 Predict Score' section to populate this table.")
