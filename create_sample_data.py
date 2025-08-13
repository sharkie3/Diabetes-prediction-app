import pandas as pd
import numpy as np
import requests
import os

def create_sample_diabetes_data():
    """
    Create sample diabetes data based on PIMA Indians Diabetes dataset characteristics
    """
    np.random.seed(42)
    
    # Number of samples
    n_samples = 768
    
    # Create features with realistic distributions
    pregnancies = np.random.poisson(3, n_samples)  # Poisson distribution for pregnancies
    pregnancies = np.clip(pregnancies, 0, 17)
    
    # Glucose levels (higher for diabetic patients)
    glucose_diabetic = np.random.normal(140, 30, n_samples // 2)
    glucose_non_diabetic = np.random.normal(110, 20, n_samples // 2)
    glucose = np.concatenate([glucose_diabetic, glucose_non_diabetic])
    glucose = np.clip(glucose, 0, 300)
    
    # Blood pressure
    blood_pressure = np.random.normal(70, 12, n_samples)
    blood_pressure = np.clip(blood_pressure, 0, 120)
    
    # Skin thickness
    skin_thickness = np.random.normal(25, 15, n_samples)
    skin_thickness = np.clip(skin_thickness, 0, 100)
    
    # Insulin
    insulin = np.random.exponential(80, n_samples)
    insulin = np.clip(insulin, 0, 846)
    
    # BMI
    bmi = np.random.normal(32, 7, n_samples)
    bmi = np.clip(bmi, 18, 67)
    
    # Diabetes pedigree function
    diabetes_pedigree = np.random.exponential(0.5, n_samples)
    diabetes_pedigree = np.clip(diabetes_pedigree, 0.078, 2.42)
    
    # Age
    age = np.random.normal(33, 11, n_samples)
    age = np.clip(age, 21, 81)
    
    # Create target variable (diabetes outcome)
    # Use a combination of features to create realistic outcomes
    diabetes_score = (
        0.1 * (glucose - 120) / 30 +
        0.05 * (age - 30) / 10 +
        0.03 * (bmi - 25) / 5 +
        0.02 * (pregnancies - 3) / 3 +
        0.01 * (blood_pressure - 70) / 10 +
        np.random.normal(0, 0.1, n_samples)
    )
    
    outcome = (diabetes_score > 0.3).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': diabetes_pedigree,
        'Age': age,
        'Outcome': outcome
    })
    
    # Add some missing values (zeros) to simulate real data
    missing_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in missing_columns:
        # Add 5-15% missing values
        missing_mask = np.random.random(n_samples) < np.random.uniform(0.05, 0.15)
        df.loc[missing_mask, col] = 0
    
    return df

def download_real_data():
    """
    Try to download the real PIMA Indians Diabetes dataset
    """
    try:
        # UCI Diabetes dataset URL
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        
        # Column names for the dataset
        column_names = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
        ]
        
        print("Downloading PIMA Indians Diabetes dataset...")
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        # Read the CSV data
        df = pd.read_csv(url, names=column_names)
        
        print(f"Dataset downloaded successfully! Shape: {df.shape}")
        return df
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Creating sample dataset instead...")
        return None

def main():
    """
    Main function to create or download diabetes dataset
    """
    # Try to download real data first
    df = download_real_data()
    
    # If download fails, create sample data
    if df is None:
        df = create_sample_diabetes_data()
        print("Sample dataset created successfully!")
    
    # Save to data directory
    output_path = "data/diabetes.csv"
    df.to_csv(output_path, index=False)
    
    print(f"Dataset saved to: {output_path}")
    print(f"Dataset shape: {df.shape}")
    
    # Display basic info
    print("\nDataset Info:")
    print(df.info())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nBasic statistics:")
    print(df.describe())
    print(f"\nTarget distribution:")
    print(df['Outcome'].value_counts())
    print(f"Class balance: {df['Outcome'].value_counts(normalize=True)}")

if __name__ == "__main__":
    main() 