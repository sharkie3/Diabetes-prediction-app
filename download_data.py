import pandas as pd
import requests
import os

def download_diabetes_dataset():
    """
    Download the PIMA Indians Diabetes dataset from UCI repository
    """
    # UCI Diabetes dataset URL
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    
    # Column names for the dataset
    column_names = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
    ]
    
    try:
        print("Downloading PIMA Indians Diabetes dataset...")
        response = requests.get(url)
        response.raise_for_status()
        
        # Read the CSV data
        df = pd.read_csv(url, names=column_names)
        
        # Save to data directory
        output_path = "data/diabetes.csv"
        df.to_csv(output_path, index=False)
        
        print(f"Dataset downloaded successfully! Shape: {df.shape}")
        print(f"Saved to: {output_path}")
        
        # Display basic info
        print("\nDataset Info:")
        print(df.info())
        print("\nFirst 5 rows:")
        print(df.head())
        print("\nBasic statistics:")
        print(df.describe())
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")

if __name__ == "__main__":
    download_diabetes_dataset() 