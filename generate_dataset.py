import pandas as pd
import numpy as np
import os

def generate_student_data(num_samples=1000, seed=42):
    """
    Generates a realistic synthetic student performance dataset.
    """
    np.random.seed(seed)
    
    # 1. Study Hours: normally distributed around 5 hours, clipped between 1 and 10
    study_hours = np.random.normal(loc=5.5, scale=2.0, size=num_samples)
    study_hours = np.clip(study_hours, 1.0, 10.0)
    
    # 2. Attendance Percentage: normally distributed around 85%, clipped between 50% and 100%
    attendance = np.random.normal(loc=83.0, scale=10.0, size=num_samples)
    attendance = np.clip(attendance, 50.0, 100.0)
    
    # 3. Previous Exam Score: normally distributed around 70, clipped between 30 and 100
    previous_score = np.random.normal(loc=68.0, scale=12.0, size=num_samples)
    previous_score = np.clip(previous_score, 30.0, 100.0)
    
    # 4. Assignments Completed: binomial distribution (out of 10 assignments)
    # Higher attendance usually means more completed assignments
    prob_completed = 0.5 + (attendance - 50.0) / 100.0  # probability ranges from 0.5 to 1.0
    prob_completed = np.clip(prob_completed, 0.2, 0.95)
    assignments_completed = np.random.binomial(n=10, p=prob_completed)
    
    # 5. Participation Score: integer between 1 and 10
    # Positively correlated with attendance
    participation_base = (attendance / 10.0) + np.random.normal(loc=0.0, scale=1.5, size=num_samples)
    participation_score = np.clip(np.round(participation_base), 1, 10).astype(int)
    
    # 6. Extracurricular Activities: Yes / No
    extracurricular = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.45, 0.55])
    extracurricular_numeric = np.where(extracurricular == 'Yes', 1.0, 0.0)
    
    # 7. Final Exam Score (Target Variable)
    # Formulate a linear combination with some random noise
    # Base intercept = 12
    # Weights: Study Hours (2.4), Attendance (0.35), Previous Score (0.3), Assignments (1.6), Participation (0.7), Extracurricular (1.5)
    noise = np.random.normal(loc=0.0, scale=3.5, size=num_samples)
    
    final_score = (
        12.0 +
        2.4 * study_hours +
        0.35 * attendance +
        0.30 * previous_score +
        1.6 * assignments_completed +
        0.7 * participation_score +
        1.5 * extracurricular_numeric +
        noise
    )
    
    # Clip Final Score to be realistic (between 40 and 100) and round to integer
    final_score = np.clip(np.round(final_score), 40.0, 100.0).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Study_Hours': np.round(study_hours, 1),
        'Attendance_Percentage': np.round(attendance, 1),
        'Previous_Exam_Score': np.round(previous_score).astype(int),
        'Assignments_Completed': assignments_completed,
        'Participation_Score': participation_score,
        'Extracurricular_Activities': extracurricular,
        'Final_Score': final_score
    })
    
    # Add a few duplicate records and missing values to demonstrate data cleaning in train_model.py
    # Add 5 duplicate records
    duplicates = df.sample(n=5, random_state=101)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # Introduce some random missing values (NaNs) in study hours, attendance, and previous score (approx 2% missing)
    mask_study = np.random.random(size=len(df)) < 0.02
    mask_attendance = np.random.random(size=len(df)) < 0.02
    mask_prev = np.random.random(size=len(df)) < 0.01
    
    df.loc[mask_study, 'Study_Hours'] = np.nan
    df.loc[mask_attendance, 'Attendance_Percentage'] = np.nan
    df.loc[mask_prev, 'Previous_Exam_Score'] = np.nan
    
    return df

if __name__ == '__main__':
    print("Generating student performance dataset...")
    df = generate_student_data()
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully with {df.shape[0]} rows and saved to '{output_path}'.")
    print("\nDataset Summary:")
    print(df.info())
    print("\nFirst 5 rows:")
    print(df.head())
