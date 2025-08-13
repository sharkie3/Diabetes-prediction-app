# 🏥 Diabetes Prediction Machine Learning Project

A comprehensive machine learning project that predicts diabetes risk using the PIMA Indians Diabetes dataset. The project includes data exploration, preprocessing, model training, and a web application for predictions.

## 📋 Project Overview

This project demonstrates a complete machine learning workflow:

- **Data Exploration**: Comprehensive EDA with visualizations
- **Data Preprocessing**: Handling missing values, feature scaling, and class balancing
- **Model Training**: Multiple ML algorithms with performance comparison
- **Web Application**: Interactive Streamlit app for real-time predictions

### 🎯 Key Features

- **Multiple ML Models**: Logistic Regression, SVM, Random Forest, XGBoost
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score, AUC
- **Class Balancing**: SMOTE for handling imbalanced dataset
- **Interactive Web App**: User-friendly Streamlit interface
- **Feature Importance**: Model interpretability with SHAP analysis

## 📁 Project Structure

```
diabetes-prediction-app/
├── data/
│   └── diabetes.csv              # PIMA Indians Diabetes dataset
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb   # Data preprocessing and feature engineering
│   └── 03_model_training.ipynb  # Model training and comparison
├── models/
│   ├── best_model.pkl           # Best trained model
│   ├── scaler.pkl              # Fitted StandardScaler
│   └── preprocessed_data.pkl    # Preprocessed datasets
├── app/
│   └── app.py                   # Streamlit web application
├── requirements.txt             # Python dependencies
├── download_data.py            # Script to download dataset
└── README.md                   # Project documentation
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or download the project
cd diabetes-prediction-app

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
# Download the PIMA Indians Diabetes dataset
python download_data.py
```

### 3. Run Jupyter Notebooks

```bash
# Start Jupyter
python -m notebook

# Open notebooks in order:
# 1. notebooks/01_eda.ipynb
# 2. notebooks/02_preprocessing.ipynb
# 3. notebooks/03_model_training.ipynb
```

### 4. Launch Web Application

```bash
# Navigate to app directory
cd app

# Run Streamlit app
streamlit run app.py
```

The app will be available at `http://localhost:8501`

## 📊 Dataset Information

### PIMA Indians Diabetes Dataset

- **Source**: UCI Machine Learning Repository
- **Features**: 8 clinical attributes
- **Target**: Binary (0 = No Diabetes, 1 = Diabetes)
- **Samples**: 768 patients
- **Features**:
  - Pregnancies: Number of times pregnant
  - Glucose: Plasma glucose concentration
  - BloodPressure: Diastolic blood pressure
  - SkinThickness: Triceps skin fold thickness
  - Insulin: 2-Hour serum insulin
  - BMI: Body mass index
  - DiabetesPedigreeFunction: Diabetes pedigree function
  - Age: Age in years

## 🔬 Data Preprocessing

### Missing Value Handling
- Zeros in specific columns (Glucose, BloodPressure, SkinThickness, Insulin, BMI) are treated as missing values
- Median imputation strategy applied

### Feature Scaling
- StandardScaler applied to all features
- Scaler saved for consistent preprocessing in production

### Class Balancing
- SMOTE applied to training data only
- Maintains realistic test set distribution

## 🤖 Machine Learning Models

### Models Trained
1. **Logistic Regression**: Linear model with good interpretability
2. **Support Vector Machine (SVM)**: Non-linear classification
3. **Random Forest**: Ensemble method with feature importance
4. **XGBoost**: Advanced gradient boosting

### Performance Metrics
- **Primary Metric**: Recall (sensitivity)
- **Secondary Metrics**: Accuracy, Precision, F1-Score, AUC
- **Model Selection**: Based on highest recall score

## 🎯 Model Performance

Typical performance metrics (may vary based on training):

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| Logistic Regression | ~0.75 | ~0.70 | ~0.65 | ~0.67 | ~0.80 |
| SVM | ~0.78 | ~0.72 | ~0.68 | ~0.70 | ~0.82 |
| Random Forest | ~0.80 | ~0.75 | ~0.72 | ~0.73 | ~0.85 |
| XGBoost | ~0.82 | ~0.77 | ~0.75 | ~0.76 | ~0.87 |

## 🌐 Web Application Features

### Interactive Interface
- **Input Forms**: All 8 clinical features with validation
- **Real-time Prediction**: Instant diabetes risk assessment
- **Visual Results**: Gauge charts and probability displays
- **Feature Importance**: Model interpretability visualization

### User Experience
- **Responsive Design**: Works on desktop and mobile
- **Helpful Tooltips**: Information for each input field
- **Risk Interpretation**: Clear explanations of results
- **Health Recommendations**: Personalized advice based on prediction

## 📈 Key Insights

### Data Analysis Findings
1. **Class Imbalance**: More non-diabetic cases than diabetic
2. **Missing Data**: Significant zeros in Insulin and SkinThickness
3. **Feature Correlations**: Glucose shows strongest correlation with diabetes
4. **Age Distribution**: Higher diabetes risk with increasing age

### Model Insights
1. **Feature Importance**: Glucose and BMI are most predictive
2. **Model Performance**: XGBoost typically achieves best results
3. **Balancing Impact**: SMOTE improves model sensitivity
4. **Scalability**: Models can handle real-time predictions

## 🔧 Technical Details

### Dependencies
- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn, xgboost
- **Visualization**: matplotlib, seaborn, plotly
- **Web App**: streamlit
- **Model Interpretation**: shap
- **Class Balancing**: imbalanced-learn

### Model Persistence
- **Pickle Format**: Models and scalers saved as .pkl files
- **Version Control**: Model files should be tracked in production
- **Compatibility**: Ensure same Python version for loading

## 🚨 Important Notes

### Medical Disclaimer
⚠️ **This application is for educational purposes only. It should not be used for actual medical diagnosis. Always consult with healthcare professionals for proper medical advice.**

### Limitations
- Dataset is from a specific population (PIMA Indians)
- Limited sample size (768 patients)
- Binary classification (diabetic/non-diabetic)
- No temporal information or progression tracking

### Production Considerations
- Model retraining strategies
- Data drift monitoring
- A/B testing for model updates
- Security and privacy compliance
- Scalability for high traffic

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is for educational purposes. Please ensure compliance with data usage and medical regulations in your jurisdiction.

## 📞 Support

For questions or issues:
1. Check the documentation
2. Review the notebooks for implementation details
3. Open an issue on the repository

---

**Happy Learning! 🎓**

*Built with ❤️ for machine learning education* 
