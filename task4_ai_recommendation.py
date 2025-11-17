# Task 4: AI Doctor Recommendation Generator

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def generate_doctor_recommendation(age, medical_condition, medication, test_result):
    """
    Generate AI-powered doctor-style recommendation based on patient data
    """
    
    # Base recommendation structure
    recommendation = f"""
================================================================================
                    AI DOCTOR RECOMMENDATION REPORT
================================================================================

PATIENT PROFILE:
  - Age: {age} years
  - Medical Condition: {medical_condition}
  - Current Medication: {medication}
  - Test Result: {test_result}

"""
    
    # Condition-specific recommendations
    condition_advice = {
        'Diabetes': {
            'Normal': 'Continue current diabetes management. Monitor blood glucose regularly. Maintain balanced diet with controlled carbohydrate intake.',
            'Abnormal': 'URGENT: Adjust insulin/medication dosage. Schedule endocrinologist consultation within 48 hours. Strict dietary control required.',
            'Inconclusive': 'Repeat HbA1c and fasting glucose tests. Monitor blood sugar levels 3x daily. Review medication effectiveness.'
        },
        'Hypertension': {
            'Normal': 'Blood pressure well-controlled. Continue current medication. Maintain low-sodium diet and regular exercise.',
            'Abnormal': 'ALERT: Elevated BP detected. Increase monitoring frequency. Consider medication adjustment. Reduce salt intake immediately.',
            'Inconclusive': 'Recheck BP over 24-hour period. Assess medication compliance. Evaluate lifestyle factors affecting readings.'
        },
        'Cancer': {
            'Normal': 'Stable condition. Continue treatment protocol. Regular oncology follow-ups essential. Maintain nutritional support.',
            'Abnormal': 'CRITICAL: Consult oncologist immediately. May require treatment modification or additional interventions. Close monitoring needed.',
            'Inconclusive': 'Additional diagnostic imaging recommended. Tumor marker tests advised. Schedule oncology review within 1 week.'
        },
        'Asthma': {
            'Normal': 'Respiratory function stable. Continue preventer medication. Avoid known triggers. Keep rescue inhaler accessible.',
            'Abnormal': 'WARNING: Lung function compromised. Increase controller medication. Avoid allergens. Emergency inhaler on hand at all times.',
            'Inconclusive': 'Spirometry test recommended. Review inhaler technique. Assess environmental triggers. Consider allergy testing.'
        },
        'Arthritis': {
            'Normal': 'Joint inflammation controlled. Continue anti-inflammatory medication. Physical therapy beneficial. Maintain healthy weight.',
            'Abnormal': 'Increased inflammation detected. Pain management review needed. Consider corticosteroid injection. Limit joint stress.',
            'Inconclusive': 'Repeat inflammatory markers (CRP, ESR). X-ray or MRI may be needed. Assess medication effectiveness.'
        },
        'Obesity': {
            'Normal': 'Metabolic parameters stable. Continue weight management program. Regular exercise crucial. Nutritionist consultation advised.',
            'Abnormal': 'CONCERN: Metabolic complications detected. Intensive weight loss program required. Screen for diabetes and cardiovascular risk.',
            'Inconclusive': 'Comprehensive metabolic panel needed. Thyroid function test. Evaluate for sleep apnea. Dietary assessment required.'
        }
    }
    
    # Age-specific considerations
    if age < 30:
        age_advice = "Young adult: Focus on preventive care and healthy lifestyle habits. Regular health screenings important."
    elif age < 50:
        age_advice = "Middle age: Increased focus on chronic disease prevention. Annual health check-ups recommended."
    elif age < 70:
        age_advice = "Senior: Enhanced monitoring required. Screen for age-related complications. Medication review essential."
    else:
        age_advice = "Elderly: Comprehensive geriatric assessment needed. Fall prevention important. Polypharmacy review advised."
    
    # Get specific advice
    if medical_condition in condition_advice:
        specific_advice = condition_advice[medical_condition].get(test_result, 
                         'Continue current treatment plan. Regular monitoring advised.')
    else:
        specific_advice = 'Continue prescribed treatment. Regular follow-up with healthcare provider recommended.'
    
    # Medication-specific notes
    med_notes = {
        'Aspirin': 'Monitor for bleeding risk. Take with food to reduce gastric irritation.',
        'Ibuprofen': 'Use lowest effective dose. Monitor kidney function if long-term use.',
        'Paracetamol': 'Safe for most patients. Do not exceed 4g daily. Liver-friendly option.',
        'Penicillin': 'Complete full antibiotic course. Watch for allergic reactions.',
        'Lipitor': 'Take at bedtime for optimal effect. Monitor liver enzymes periodically.'
    }
    
    med_note = med_notes.get(medication, 'Follow prescribed dosage instructions carefully.')
    
    # Compile full recommendation
    recommendation += f"""CLINICAL ASSESSMENT:
{specific_advice}

AGE-RELATED CONSIDERATIONS:
{age_advice}

MEDICATION GUIDANCE:
{med_note}

GENERAL HEALTH ADVICE:
  - Maintain regular sleep schedule (7-8 hours)
  - Stay hydrated (8 glasses of water daily)
  - Balanced diet rich in fruits and vegetables
  - Regular physical activity (30 min, 5x/week)
  - Stress management and mental health care
  - Avoid smoking and limit alcohol consumption

FOLLOW-UP PLAN:
"""
    
    if test_result == 'Abnormal':
        recommendation += "  - URGENT: Schedule appointment within 3-5 days\n"
        recommendation += "  - Repeat tests as advised by physician\n"
        recommendation += "  - Daily symptom monitoring required\n"
    elif test_result == 'Inconclusive':
        recommendation += "  - Schedule follow-up within 1-2 weeks\n"
        recommendation += "  - Additional diagnostic tests needed\n"
        recommendation += "  - Keep symptom diary\n"
    else:
        recommendation += "  - Routine follow-up in 3-6 months\n"
        recommendation += "  - Continue current management plan\n"
        recommendation += "  - Annual comprehensive health screening\n"
    
    recommendation += """
WARNING - EMERGENCY SIGNS - Seek immediate medical attention if:
  - Severe chest pain or difficulty breathing
  - Sudden severe headache or vision changes
  - Uncontrolled bleeding or severe pain
  - Loss of consciousness or confusion
  - Severe allergic reaction symptoms

================================================================================
Note: This AI-generated recommendation is for informational purposes only.
Always consult with a qualified healthcare professional for medical decisions.
================================================================================
"""
    
    return recommendation


# Main execution
if __name__ == "__main__":
    print("="*80)
    print("TASK 4: AI DOCTOR RECOMMENDATION GENERATOR")
    print("="*80)
    
    # Load data and train model (from Task 2)
    df = pd.read_csv('healthcare_dataset.csv')
    df = df.dropna(subset=['Test Results', 'Billing Amount'])
    
    features = ['Age', 'Gender', 'Blood Type', 'Medical Condition', 
                'Billing Amount', 'Room Number', 'Admission Type', 'Medication']
    
    X = df[features].copy()
    y = df['Test Results']
    
    # Encode categorical variables
    le_dict = {}
    for col in X.select_dtypes(include='object').columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le
    
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    # Get a sample patient
    sample_idx = X_test.index[0]
    sample_patient = df.loc[sample_idx]
    
    # Predict test result
    sample_features = X_test.iloc[0:1]
    predicted_result = le_target.inverse_transform(model.predict(sample_features))[0]
    
    # Generate recommendation
    print("\n" + "="*80)
    print("SAMPLE AI DOCTOR RECOMMENDATION")
    print("="*80)
    
    recommendation = generate_doctor_recommendation(
        age=int(sample_patient['Age']),
        medical_condition=sample_patient['Medical Condition'],
        medication=sample_patient['Medication'],
        test_result=predicted_result
    )
    
    print(recommendation)
    
    # Save to file
    with open('ai_doctor_recommendation.txt', 'w') as f:
        f.write(recommendation)
    
    print("\nRecommendation saved to 'ai_doctor_recommendation.txt'")
    
    # Generate recommendations for multiple samples
    print("\n" + "="*80)
    print("GENERATING RECOMMENDATIONS FOR 3 SAMPLE PATIENTS")
    print("="*80)
    
    for i in range(min(3, len(X_test))):
        sample_idx = X_test.index[i]
        sample_patient = df.loc[sample_idx]
        sample_features = X_test.iloc[i:i+1]
        predicted_result = le_target.inverse_transform(model.predict(sample_features))[0]
        
        print(f"\n{'-'*80}")
        print(f"PATIENT {i+1}: {sample_patient['Name']}")
        print(f"Age: {sample_patient['Age']}, Condition: {sample_patient['Medical Condition']}")
        print(f"Predicted Test Result: {predicted_result}")
        print(f"{'-'*80}")
