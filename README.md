# Student Performance Prediction System 🎓

A complete, production-ready Machine Learning system that predicts a student's final exam score based on academic and engagement factors. The project features synthetic dataset generation, multiple trained regression models (Linear Regression, Decision Tree, Random Forest), a modular pipeline, and a highly polished, interactive Streamlit web dashboard.

---

## 📌 Project Overview
Predicting student outcomes allows educational institutions and educators to proactively identify students who need support. This system provides a web-based dashboard where a user can enter parameters (such as study hours, attendance percentage, previous exam scores, homework completion rate, and participation score) to predict final exam scores instantly.

It also gives **actionable, personalized recommendations** to help the student improve their grades and allows exporting reports as high-quality PDFs.

---

## ✨ Features
1. **Realistic Synthetic Data Generator**: Generates realistic data representing 1,000+ students, introducing natural correlations, missing data, and duplicates to demonstrate real-world data cleaning.
2. **Robust ML Pipeline**:
   - Automated cleaning (duplicate removal & median imputation).
   - Pipeline scaling (`StandardScaler`).
   - Multiple algorithm comparison (Linear Regression, Decision Tree, Random Forest).
   - Automated serialization (`model.pkl`) of the best-performing model (Random Forest, $R^2 \approx 0.76$).
3. **Streamlit UI/UX Dashboard**:
   - Modern, customized CSS layout (glassmorphism cards, responsive metrics, responsive buttons).
   - **Score Predictor Page**: Live prediction, interactive Gauge/Scale indicator (built with Plotly), and dynamic recommendation logs.
   - **Data Analytics (EDA)**: Interactive distribution plots, correlation matrix heatmaps, trend lines, and feature importance charts.
   - **Prediction Logs**: Persistent historical database (`prediction_history.csv`) with full visualization and CSV download/export options.
4. **PDF Reports**: One-click professional PDF generation containing academic indicators, prediction details, performance level category, and tailored improvements.

---

## 📂 Project Directory Structure
```
student-performance-prediction/ (workspace root)
├── app.py                      # Main Streamlit web application
├── train_model.py              # ML pipeline (loads, cleans, trains, evaluates, exports)
├── generate_dataset.py         # Synthetic student dataset generator
├── dataset.csv                 # Generated dataset (output of generate_dataset.py)
├── model.pkl                   # Saved best model + scaler pipeline (output of train_model.py)
├── requirements.txt            # Project dependencies
├── README.md                   # Comprehensive documentation (this file)
└── assets/
    ├── custom.css              # Custom styling for Streamlit
    └── prediction_history.csv  # Log of predictions (created on first prediction)
```

---

## 🛠️ Technologies Used
- **Language**: Python 3.8+
- **Data Manipulation**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn` (StandardScaler, Pipeline, LinearRegression, DecisionTreeRegressor, RandomForestRegressor)
- **Visualization**: `plotly`, `matplotlib`, `seaborn`
- **Web App**: `streamlit`
- **Report Generation**: `fpdf2`

---

## 📊 Dataset Features
The model operates on the following predictors:
- `Study_Hours`: Daily study duration in hours (Range: 1.0 to 10.0)
- `Attendance_Percentage`: School class attendance percentage (Range: 50% to 100%)
- `Previous_Exam_Score`: Marks scored in previous tests (Range: 30 to 100)
- `Assignments_Completed`: Number of submitted homework out of 10 (Range: 0 to 10)
- `Participation_Score`: Class behavior/participation grade (Range: 1 to 10)
- `Extracurricular_Activities`: Student involvement in active clubs/sports (Yes/No)

Target Variable:
- `Final_Score`: Calculated predicted final exam grade (Range: 40 to 100)

---

## 🚀 Installation & Setup Steps

### 1. Clone or Download this Repository
Download these files to your local directory.

### 2. Install Dependencies
Open your command terminal, navigate to the folder, and run:
```bash
pip install -r requirements.txt
```

### 3. Generate the Dataset
Create the synthetic student CSV dataset:
```bash
python generate_dataset.py
```

### 4. Train the ML Models
Clean the dataset, train regressors, compare performance, and save the best model:
```bash
python train_model.py
```
*Note: This generates `model.pkl`.*

### 5. Launch the Web Application
Start the Streamlit dashboard server:
```bash
streamlit run app.py
```

---

## 📝 Usage Guide
1. **Interactive Predictions**: Open the local web link (usually `http://localhost:8501`), select **Predict Score** on the sidebar, change the academic parameters using sliders, and click **Predict Performance Score**.
2. **Download Report**: Click **Download Detailed PDF Report** to save a PDF of the student's marks predictions.
3. **Check EDA Dashboards**: Select **Data Analytics (EDA)** to inspect correlations, distributions, and feature importances.
4. **Log Analysis**: Select **Prediction History** to view past prediction sessions and download them as a spreadsheet (.csv).

---

## 🔮 Future Enhancements
- Integrate a database (e.g. SQLite, PostgreSQL) to manage multi-student records.
- Add multi-student batch CSV file predictions.
- Implement classification algorithms to predict pass/fail boundaries.
- Introduce student target grades to compute exactly how many extra hours they must study to reach their goals.
