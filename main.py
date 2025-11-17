"""
Healthcare Patient Risk Analysis - Complete Assignment
AI/ML Intern - Novintix Assessment

This script executes all 4 tasks sequentially:
1. Exploratory Data Analysis (EDA)
2. Supervised Learning (Test Results Prediction)
3. Unsupervised Learning (Anomaly Detection)
4. AI Doctor Recommendation Generator
"""

import subprocess
import sys
import os

def print_header(task_name):
    print("\n" + "="*80)
    print(f"  {task_name}")
    print("="*80 + "\n")

def run_task(script_name, task_name):
    print_header(task_name)
    try:
        subprocess.run([sys.executable, script_name], check=True)
        print(f"\n✓ {task_name} completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error in {task_name}: {e}")
        return False
    return True

def main():
    print("\n" + "="*80)
    print(" "*20 + "HEALTHCARE PATIENT RISK ANALYSIS")
    print(" "*25 + "AI/ML INTERN ASSIGNMENT")
    print("="*80 + "\n")
    
    # Check if dataset exists
    if not os.path.exists('healthcare_dataset.csv'):
        print("✗ Error: healthcare_dataset.csv not found!")
        print("Please ensure the dataset is in the current directory.")
        return
    
    print("Dataset found: healthcare_dataset.csv")
    print("\nStarting analysis pipeline...\n")
    
    tasks = [
        ('task2_supervised.py', 'TASK 2: SUPERVISED LEARNING'),
        ('task3_anomaly_detection.py', 'TASK 3: ANOMALY DETECTION'),
        ('task4_ai_recommendation.py', 'TASK 4: AI DOCTOR RECOMMENDATION')
    ]
    
    completed = 0
    for script, task_name in tasks:
        if run_task(script, task_name):
            completed += 1
        else:
            print(f"\nStopping execution due to error in {task_name}")
            break
    
    print("\n" + "="*80)
    print(f"EXECUTION SUMMARY: {completed}/{len(tasks)} tasks completed")
    print("="*80)
    
    if completed == len(tasks):
        print("\n✓ All tasks completed successfully!")
        print("\nGenerated files:")
        print("  • predictions.csv - Supervised learning predictions")
        print("  • detected_anomalies.csv - Detected billing anomalies")
        print("  • ai_doctor_recommendation.txt - Sample AI recommendation")
        print("  • confusion_matrix.png - Model performance visualization")
        print("  • feature_importance.png - Feature importance chart")
        print("  • anomaly_detection.png - Anomaly detection visualization")
        print("\nFor EDA visualizations, run the Jupyter notebook: healthcare_analysis.ipynb")
    
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()
