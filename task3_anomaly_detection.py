# Task 3: Unsupervised Learning - Anomaly Detection in Billing Amounts

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('healthcare_dataset.csv')
df = df.dropna(subset=['Billing Amount'])

# Prepare data for anomaly detection
X = df[['Billing Amount']].values

# Train Isolation Forest
iso_forest = IsolationForest(contamination=0.05, random_state=42)
df['Anomaly'] = iso_forest.fit_predict(X)
df['Anomaly_Label'] = df['Anomaly'].map({1: 'Normal', -1: 'Anomaly'})

# Get anomalies
anomalies = df[df['Anomaly'] == -1].copy()
normal = df[df['Anomaly'] == 1].copy()

print("="*60)
print("TASK 3: ANOMALY DETECTION IN BILLING AMOUNTS")
print("="*60)
print(f"\nTotal records: {len(df)}")
print(f"Normal cases: {len(normal)} ({len(normal)/len(df)*100:.1f}%)")
print(f"Anomalies detected: {len(anomalies)} ({len(anomalies)/len(df)*100:.1f}%)")

print(f"\n{'='*60}")
print("BILLING AMOUNT STATISTICS")
print("="*60)
print(f"Overall Mean: ${df['Billing Amount'].mean():.2f}")
print(f"Overall Median: ${df['Billing Amount'].median():.2f}")
print(f"Overall Std: ${df['Billing Amount'].std():.2f}")
print(f"\nNormal Cases Mean: ${normal['Billing Amount'].mean():.2f}")
print(f"Anomaly Cases Mean: ${anomalies['Billing Amount'].mean():.2f}")

# Visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Histogram with anomalies
axes[0, 0].hist(normal['Billing Amount'], bins=30, alpha=0.7, label='Normal', color='green')
axes[0, 0].hist(anomalies['Billing Amount'], bins=30, alpha=0.7, label='Anomaly', color='red')
axes[0, 0].set_xlabel('Billing Amount ($)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Billing Amount Distribution', fontweight='bold')
axes[0, 0].legend()

# Scatter plot
axes[0, 1].scatter(normal.index, normal['Billing Amount'], c='green', alpha=0.5, s=20, label='Normal')
axes[0, 1].scatter(anomalies.index, anomalies['Billing Amount'], c='red', alpha=0.8, s=50, label='Anomaly')
axes[0, 1].set_xlabel('Patient Index')
axes[0, 1].set_ylabel('Billing Amount ($)')
axes[0, 1].set_title('Anomaly Detection Scatter Plot', fontweight='bold')
axes[0, 1].legend()

# Box plot comparison
data_to_plot = [normal['Billing Amount'], anomalies['Billing Amount']]
axes[1, 0].boxplot(data_to_plot, labels=['Normal', 'Anomaly'])
axes[1, 0].set_ylabel('Billing Amount ($)')
axes[1, 0].set_title('Box Plot Comparison', fontweight='bold')

# Anomaly by Medical Condition
if 'Medical Condition' in anomalies.columns:
    condition_counts = anomalies['Medical Condition'].value_counts()
    axes[1, 1].bar(condition_counts.index, condition_counts.values, color='crimson')
    axes[1, 1].set_xlabel('Medical Condition')
    axes[1, 1].set_ylabel('Anomaly Count')
    axes[1, 1].set_title('Anomalies by Medical Condition', fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('anomaly_detection.png', dpi=300, bbox_inches='tight')
plt.show()

# Detailed anomaly analysis
print(f"\n{'='*60}")
print("TOP 10 ANOMALOUS CASES")
print("="*60)
anomaly_details = anomalies[['Name', 'Age', 'Medical Condition', 
                              'Billing Amount', 'Admission Type']].sort_values(
                                  'Billing Amount', ascending=False).head(10)
print(anomaly_details.to_string(index=False))

# Interpretation
print(f"\n{'='*60}")
print("ANOMALY INTERPRETATION")
print("="*60)

high_billing = anomalies[anomalies['Billing Amount'] > df['Billing Amount'].quantile(0.75)]
low_billing = anomalies[anomalies['Billing Amount'] < df['Billing Amount'].quantile(0.25)]

print(f"\n1. High Billing Anomalies: {len(high_billing)} cases")
print(f"   - These represent unusually expensive treatments")
print(f"   - Average: ${high_billing['Billing Amount'].mean():.2f}")
print(f"   - May indicate complex procedures or extended stays")

print(f"\n2. Low Billing Anomalies: {len(low_billing)} cases")
print(f"   - These represent unusually low billing amounts")
print(f"   - Average: ${low_billing['Billing Amount'].mean():.2f}")
print(f"   - May indicate data entry errors or special cases")

if 'Medical Condition' in anomalies.columns:
    print(f"\n3. Most Common Conditions in Anomalies:")
    for condition, count in anomalies['Medical Condition'].value_counts().head(3).items():
        print(f"   - {condition}: {count} cases")

# Save anomalies
anomalies_export = anomalies[['Name', 'Age', 'Gender', 'Medical Condition', 
                               'Billing Amount', 'Admission Type', 'Anomaly_Label']]
anomalies_export.to_csv('detected_anomalies.csv', index=False)
print("\nAnomalies saved to 'detected_anomalies.csv'")
