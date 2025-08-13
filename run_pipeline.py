import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def run_complete_pipeline():
    """
    Run the complete ML pipeline: preprocessing, training, and saving models
    """
    print("🚀 Starting Diabetes Prediction Pipeline...")
    
    # Step 1: Load data
    print("\n📊 Step 1: Loading data...")
    try:
        df = pd.read_csv('data/diabetes.csv')
        print(f"✅ Data loaded successfully! Shape: {df.shape}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False
    
    # Step 2: Preprocessing
    print("\n🔧 Step 2: Data preprocessing...")
    
    # Separate features and target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Handle missing values (zeros)
    columns_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in columns_with_zeros:
        X[col] = X[col].replace(0, np.nan)
    
    # Impute missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"✅ Preprocessing completed!")
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Step 3: Train models
    print("\n🤖 Step 3: Training models...")
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    results = {}
    best_model = None
    best_recall = 0
    
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'AUC': roc_auc_score(y_test, y_pred_proba)
        }
        
        results[name] = metrics
        
        # Select best model based on recall
        if metrics['Recall'] > best_recall:
            best_recall = metrics['Recall']
            best_model = model
        
        print(f"   ✅ {name} - Recall: {metrics['Recall']:.4f}")
    
    # Step 4: Save models and data
    print("\n💾 Step 4: Saving models and data...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save best model
    with open('models/best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    
    # Save scaler
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Save preprocessed data
    preprocessed_data = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }
    
    with open('models/preprocessed_data.pkl', 'wb') as f:
        pickle.dump(preprocessed_data, f)
    
    print("✅ Models and data saved successfully!")
    
    # Step 5: Display results
    print("\n📈 Step 5: Model Performance Summary")
    print("=" * 50)
    
    results_df = pd.DataFrame(results).T.round(4)
    print(results_df)
    
    # Find best model name
    best_model_name = results_df['Recall'].idxmax()
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   Selected based on: Recall (sensitivity)")
    print(f"   Best Recall: {results_df.loc[best_model_name, 'Recall']:.4f}")
    
    print("\n✅ Pipeline completed successfully!")
    return True

def test_streamlit_app():
    """
    Test if the Streamlit app can load the models
    """
    print("\n🧪 Testing Streamlit app...")
    
    try:
        # Test loading models
        with open('models/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Test prediction
        test_features = {
            'Pregnancies': 1,
            'Glucose': 120,
            'BloodPressure': 80,
            'SkinThickness': 20,
            'Insulin': 80,
            'BMI': 25.0,
            'DiabetesPedigreeFunction': 0.5,
            'Age': 30
        }
        
        features_df = pd.DataFrame([test_features])
        features_scaled = scaler.transform(features_df)
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        print(f"✅ Model loading test passed!")
        print(f"   Test prediction: {prediction} (probability: {probability:.4f})")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing Streamlit app: {e}")
        return False

def main():
    """
    Main function to run the complete pipeline
    """
    print("🏥 Diabetes Prediction Project Setup")
    print("=" * 50)
    
    # Run pipeline
    success = run_complete_pipeline()
    
    if success:
        # Test Streamlit app
        app_success = test_streamlit_app()
        
        if app_success:
            print("\n🎉 All tests passed! Project is ready to use.")
            print("\n📋 Next steps:")
            print("1. Run Jupyter notebooks for detailed analysis:")
            print("   - notebooks/01_eda.ipynb")
            print("   - notebooks/02_preprocessing.ipynb")
            print("   - notebooks/03_model_training.ipynb")
            print("\n2. Launch Streamlit app:")
            print("   cd app")
            print("   streamlit run app.py")
            print("\n3. Open browser at: http://localhost:8501")
        else:
            print("\n❌ Streamlit app test failed. Check model files.")
    else:
        print("\n❌ Pipeline failed. Check the error messages above.")

if __name__ == "__main__":
    main() 