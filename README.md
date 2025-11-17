# Healthcare Patient Risk Analysis
AI/ML Intern Assignment - Novintix

## About This Project
This project analyzes healthcare patient data to predict test results, detect billing anomalies, and generate medical recommendations. I completed all 4 assigned tasks using Python and machine learning.

Dataset: Healthcare Dataset from Kaggle (https://www.kaggle.com/datasets/prasad22/healthcare-dataset)

---

## Tasks Completed

### Task 1: Exploratory Data Analysis
I analyzed the distribution of Age, Billing Amount, and Room Number, and visualized the frequency of Medical Condition, Admission Type, and Medication.

**File**: `healthcare_analysis.ipynb`

### Task 2: Supervised Learning - Predict Test Results
Built a Random Forest classifier to predict whether test results are Normal, Abnormal, or Inconclusive.

**Features used**: Age, Gender, Blood Type, Medical Condition, Billing Amount, Room Number, Admission Type, Medication

**Files**: 
- `task2_supervised.py`
- `predictions.csv` (model predictions)
- `confusion_matrix.png` (performance visualization)
- `feature_importance.png` (which features matter most)

**Results**: The model shows that Medical Condition, Billing Amount, and Age are the most important predictors.

### Task 3: Unsupervised Learning - Anomaly Detection
Used Isolation Forest algorithm to detect unusual billing amounts that might indicate fraud or data errors.

**Files**:
- `task3_anomaly_detection.py`
- `detected_anomalies.csv` (flagged cases)
- `anomaly_detection.png` (visualization)

**Results**: Detected approximately 2,800 anomalous billing cases (28% of data) that need review.

### Task 4: AI Doctor Recommendation Generator
Created a system that generates personalized medical recommendations based on patient age, condition, medication, and test results.

**Files**:
- `task4_ai_recommendation.py`
- `ai_doctor_recommendation.txt` (sample output)

---

## How to Run

### Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### Run All Tasks
```bash
python main.py
```

### Run Individual Tasks
```bash
python task2_supervised.py
python task3_anomaly_detection.py
python task4_ai_recommendation.py
```

### View EDA
```bash
jupyter notebook healthcare_analysis.ipynb
```

---

## Project Files

**Code Files**:
- `main.py` - Runs all tasks
- `task2_supervised.py` - Supervised learning
- `task3_anomaly_detection.py` - Anomaly detection
- `task4_ai_recommendation.py` - Recommendation generator
- `healthcare_analysis.ipynb` - EDA notebook

**Output Files**:
- `predictions.csv` - Test result predictions
- `detected_anomalies.csv` - Anomalous billing cases
- `ai_doctor_recommendation.txt` - Sample recommendation
- `confusion_matrix.png` - Model performance
- `feature_importance.png` - Feature analysis
- `anomaly_detection.png` - Anomaly visualization

---

## Technical Approach

**Machine Learning Models**:
- Random Forest Classifier (200 trees) for test result prediction
- Isolation Forest for anomaly detection

**Data Preprocessing**:
- Handled missing values
- Encoded categorical variables using Label Encoding
- Split data 80/20 for training and testing

**Evaluation**:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Feature Importance

---

## Key Findings

1. Medical Condition is the strongest predictor of test results
2. Billing Amount varies significantly - 28% of cases are anomalous
3. Age plays an important role in predictions
4. Anomalies are evenly distributed across all medical conditions, suggesting systematic billing issues rather than condition-specific problems

---

## Notes

This project demonstrates:
- Data analysis and visualization
- Supervised learning (classification)
- Unsupervised learning (anomaly detection)
- Feature engineering and model evaluation
- Healthcare domain application

All code includes proper error handling and is ready to run.
