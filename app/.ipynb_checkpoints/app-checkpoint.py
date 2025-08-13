import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-card {
        background-color: #e8f4fd;
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        margin: 1rem 0;
    }
    .feature-input {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #d0d0d0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_scaler():
    """Load the trained model and scaler"""
    try:
        with open('../models/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('../models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def create_feature_inputs():
    """Create input widgets for all features"""
    st.markdown("### 📊 Patient Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0,
            max_value=20,
            value=1,
            help="Number of times pregnant"
        )
        
        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=0,
            max_value=300,
            value=120,
            help="Plasma glucose concentration (2 hours in oral glucose tolerance test)"
        )
        
        blood_pressure = st.number_input(
            "Blood Pressure (mm Hg)",
            min_value=0,
            max_value=200,
            value=80,
            help="Diastolic blood pressure"
        )
        
        skin_thickness = st.number_input(
            "Skin Thickness (mm)",
            min_value=0,
            max_value=100,
            value=20,
            help="Triceps skin fold thickness"
        )
    
    with col2:
        insulin = st.number_input(
            "Insulin Level (mu U/ml)",
            min_value=0,
            max_value=1000,
            value=80,
            help="2-Hour serum insulin"
        )
        
        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            step=0.1,
            help="Body mass index"
        )
        
        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5,
            step=0.01,
            help="Diabetes pedigree function"
        )
        
        age = st.number_input(
            "Age (years)",
            min_value=0,
            max_value=120,
            value=30,
            help="Age in years"
        )
    
    return {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': diabetes_pedigree,
        'Age': age
    }

def predict_diabetes(features, model, scaler):
    """Make diabetes prediction"""
    try:
        # Convert features to DataFrame
        features_df = pd.DataFrame([features])
        
        # Scale features
        features_scaled = scaler.transform(features_df)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        return prediction, probability
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None, None

def create_visualization(features, probability):
    """Create visualization of the prediction"""
    # Create a gauge chart for probability
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Diabetes Risk Probability (%)"},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(height=400)
    return fig

def show_feature_importance(model, features):
    """Show feature importance if available"""
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'Feature': list(features.keys()),
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title="Feature Importance",
            color='Importance',
            color_continuous_scale='Reds'
        )
        
        fig.update_layout(height=400)
        return fig
    return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🏥 Diabetes Prediction App</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    
    if model is None or scaler is None:
        st.error("❌ Model or scaler not found. Please ensure the model files are in the correct location.")
        return
    
    # Sidebar
    st.sidebar.markdown("## 📋 About")
    st.sidebar.markdown("""
    This app predicts the probability of diabetes based on clinical attributes using machine learning.
    
    **Features used:**
    - Number of Pregnancies
    - Glucose Level
    - Blood Pressure
    - Skin Thickness
    - Insulin Level
    - BMI
    - Diabetes Pedigree Function
    - Age
    
    **Model:** Trained on PIMA Indians Diabetes dataset
    """)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Feature inputs
        features = create_feature_inputs()
        
        # Prediction button
        if st.button("🔮 Predict Diabetes Risk", type="primary", use_container_width=True):
            with st.spinner("Making prediction..."):
                prediction, probability = predict_diabetes(features, model, scaler)
                
                if prediction is not None:
                    # Display results
                    st.markdown("## 📊 Prediction Results")
                    
                    # Create columns for results
                    result_col1, result_col2 = st.columns(2)
                    
                    with result_col1:
                        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                        if prediction == 1:
                            st.markdown("### 🔴 **DIABETIC**")
                            st.markdown(f"**Risk Level: High**")
                        else:
                            st.markdown("### 🟢 **NOT DIABETIC**")
                            st.markdown(f"**Risk Level: Low**")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    with result_col2:
                        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                        st.metric(
                            label="Diabetes Probability",
                            value=f"{probability:.1%}",
                            delta=f"{probability:.1%}"
                        )
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Visualization
                    st.markdown("### 📈 Risk Visualization")
                    fig = create_visualization(features, probability)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Feature importance
                    importance_fig = show_feature_importance(model, features)
                    if importance_fig:
                        st.markdown("### 🎯 Feature Importance")
                        st.plotly_chart(importance_fig, use_container_width=True)
                    
                    # Detailed interpretation
                    st.markdown("### 📝 Interpretation")
                    if probability >= 0.7:
                        st.warning("⚠️ **High Risk**: Consider consulting a healthcare provider for further evaluation.")
                    elif probability >= 0.4:
                        st.info("⚠️ **Moderate Risk**: Monitor your health and consider lifestyle changes.")
                    else:
                        st.success("✅ **Low Risk**: Continue maintaining a healthy lifestyle.")
                    
                    # Recommendations
                    st.markdown("### 💡 Recommendations")
                    if prediction == 1 or probability > 0.5:
                        st.markdown("""
                        - **Consult a healthcare provider** for proper diagnosis
                        - **Monitor blood glucose levels** regularly
                        - **Maintain a healthy diet** low in refined sugars
                        - **Exercise regularly** to improve insulin sensitivity
                        - **Maintain a healthy weight** through diet and exercise
                        """)
                    else:
                        st.markdown("""
                        - **Continue healthy lifestyle habits**
                        - **Regular check-ups** with your healthcare provider
                        - **Maintain balanced diet** and regular exercise
                        - **Monitor family history** of diabetes
                        """)
    
    with col2:
        # Information panel
        st.markdown("## ℹ️ Information")
        
        st.markdown("### 📊 Normal Ranges")
        st.markdown("""
        - **Glucose**: 70-140 mg/dL
        - **Blood Pressure**: <120/80 mm Hg
        - **BMI**: 18.5-24.9 kg/m²
        - **Age**: All ages
        """)
        
        st.markdown("### ⚠️ Disclaimer")
        st.markdown("""
        This prediction is for educational purposes only and should not replace professional medical advice. Always consult with a healthcare provider for proper diagnosis and treatment.
        """)
        
        # Model info
        st.markdown("### 🤖 Model Information")
        st.markdown("""
        - **Dataset**: PIMA Indians Diabetes
        - **Features**: 8 clinical attributes
        - **Accuracy**: Varies by model
        - **Last Updated**: Training date
        """)

if __name__ == "__main__":
    main() 