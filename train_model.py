import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_and_clean_data(file_path):
    """
    Loads dataset and performs basic cleaning and preprocessing.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at {file_path}. Run generate_dataset.py first.")
    
    # Load dataset
    df = pd.read_csv(file_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # Remove duplicates
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        df.drop_duplicates(inplace=True)
        print(f"Removed {duplicate_count} duplicate records.")
    
    # Check for missing values and impute them
    missing_vals = df.isnull().sum()
    print("Missing values per column before imputation:")
    for col, count in missing_vals.items():
        if count > 0:
            print(f"  - {col}: {count}")
            
    # Impute missing values with medians
    for col in ['Study_Hours', 'Attendance_Percentage', 'Previous_Exam_Score']:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Imputed missing values in '{col}' with median: {median_val}")
            
    # Encode categorical variable Extracurricular_Activities
    # Yes -> 1, No -> 0
    if 'Extracurricular_Activities' in df.columns:
        df['Extracurricular_Activities'] = df['Extracurricular_Activities'].map({'Yes': 1, 'No': 0})
        print("Encoded 'Extracurricular_Activities' (Yes=1, No=0).")
        
    return df

def train_and_evaluate_models(df):
    """
    Splits data, trains Linear Regression, Random Forest, and Decision Tree regressors,
    compares performance, and returns the best pipeline.
    """
    # Features and Target
    feature_cols = [
        'Study_Hours', 
        'Attendance_Percentage', 
        'Previous_Exam_Score', 
        'Assignments_Completed', 
        'Participation_Score', 
        'Extracurricular_Activities'
    ]
    X = df[feature_cols]
    y = df['Final_Score']
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\nData split: Train set = {X_train.shape[0]} samples, Test set = {X_test.shape[0]} samples.")
    
    # Models dictionary
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    }
    
    best_r2 = -float('inf')
    best_model_name = None
    best_pipeline = None
    results = {}
    
    print("\nTraining and evaluating models...")
    print("-" * 75)
    print(f"{'Model Name':<20} | {'R² Score':<10} | {'MAE':<10} | {'MSE':<10} | {'RMSE':<10}")
    print("-" * 75)
    
    for name, model in models.items():
        # Build pipeline with scaling
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', model)
        ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Predict on test set
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        results[name] = {
            'R2': r2,
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'pipeline': pipeline
        }
        
        print(f"{name:<20} | {r2:.4f}{'':<4} | {mae:.4f}{'':<4} | {mse:.4f}{'':<4} | {rmse:.4f}")
        
        # Check if this is the best model
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipeline
            
    print("-" * 75)
    print(f"Best Model Selected: {best_model_name} with R² = {best_r2:.4f}")
    
    # Extract feature importance if the model supports it
    print("\nFeature Importances / Coefficients:")
    trained_model = best_pipeline.named_steps['regressor']
    if hasattr(trained_model, 'feature_importances_'):
        importances = trained_model.feature_importances_
        for col, imp in zip(feature_cols, importances):
            print(f"  - {col}: {imp:.4f}")
    elif hasattr(trained_model, 'coef_'):
        coefficients = trained_model.coef_
        for col, coef in zip(feature_cols, coefficients):
            print(f"  - {col}: {coef:.4f}")
            
    return best_pipeline, best_model_name, results

def save_model(pipeline, model_name, filename='model.pkl'):
    """
    Saves the trained pipeline to a pickle file.
    """
    # Create metadata to save along with pipeline
    model_data = {
        'pipeline': pipeline,
        'model_name': model_name,
        'features': [
            'Study_Hours', 
            'Attendance_Percentage', 
            'Previous_Exam_Score', 
            'Assignments_Completed', 
            'Participation_Score', 
            'Extracurricular_Activities'
        ]
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"\nModel saved successfully as '{filename}'.")

if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, 'dataset.csv')
    model_output_path = os.path.join(current_dir, 'model.pkl')
    
    print("=== Student Performance Model Training Pipeline ===")
    cleaned_df = load_and_clean_data(dataset_path)
    best_pipe, best_name, all_results = train_and_evaluate_models(cleaned_df)
    save_model(best_pipe, best_name, model_output_path)
    print("=== Training Pipeline Complete ===")
