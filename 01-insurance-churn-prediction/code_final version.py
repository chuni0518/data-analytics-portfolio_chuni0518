# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load data and check structure, missing values, duplicates
df = pd.read_excel('auto_insurance_dataset.xlsx', sheet_name=0)

print("--- Data Structure ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\n--- Duplicate Rows ---")
print("Total duplicates:", df.duplicated().sum())

# 2. Count churned vs retained customers
print("\n--- Churn Value Counts ---")
print(df['Churn'].value_counts())

# 3. Plot Churn distribution as bar chart
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Churn', palette='viridis')
plt.title('Distribution of Churn')
plt.xlabel('Churn (0 = Retained, 1 = Churned)')
plt.ylabel('Count')
plt.show()

# 4. Create boxplots grouped by Churn
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.boxplot(ax=axes[0], data=df, x='Churn', y='Policy_Tenure_Yrs', palette='Set2')
axes[0].set_title('Policy Tenure vs Churn')

sns.boxplot(ax=axes[1], data=df, x='Churn', y='Annual_Premium_MYR', palette='Set2')
axes[1].set_title('Annual Premium vs Churn')

sns.boxplot(ax=axes[2], data=df, x='Churn', y='No_Claim_Discount_Pct', palette='Set2')
axes[2].set_title('No Claim Discount vs Churn')

plt.tight_layout()
plt.show()

# 5. Plot a correlation heatmap
plt.figure(figsize=(12, 10))

# Isolate numeric columns for correlation analysis
numeric_df = df.select_dtypes(include=['int64', 'float64'])
corr_matrix = numeric_df.corr()

sns.heatmap(corr_matrix, cmap='coolwarm', annot=False, fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# Identify features most correlated with Churn
print("\n--- Top Correlations with Churn ---")
print(corr_matrix['Churn'].sort_values(key=abs, ascending=False).head(6))

import matplotlib.pyplot as plt
import seaborn as sns

#Extra
# Extract the top 5 correlations (excluding 'Churn' correlating with itself)
top_corr = corr_matrix['Churn'].drop('Churn').sort_values(key=abs, ascending=False).head(5)

# Sort the values from lowest to highest for a cleaner-looking chart
top_corr_sorted = top_corr.sort_values() 

# Create the figure
plt.figure(figsize=(10, 6))

# Assign red for negative correlations and blue for positive
colors = ['#d73027' if x < 0 else '#4575b4' for x in top_corr_sorted.values]

# Plot the horizontal bar chart
sns.barplot(x=top_corr_sorted.values, y=top_corr_sorted.index, palette=colors)

# Formatting the plot
plt.title('Top 5 Features Correlated with Churn', fontsize=14, pad=15)
plt.xlabel('Correlation Coefficient', fontsize=12)
plt.ylabel('Feature', fontsize=12)

# Add the exact numerical values next to the bars
for index, value in enumerate(top_corr_sorted.values):
    plt.text(value, index, f" {value:.4f} ", va='center',
             ha='left' if value > 0 else 'right',
             fontsize=11)

# Adjust layout and display
plt.xlim(-0.10, 0.15) # Adjusting axis limits to make room for text labels
plt.tight_layout()
plt.show()


#Question 2
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. Handle missing values
# Since 'Claim_Severity' is NaN for customers who never made a claim, we fill missing values with 0.
df['Claim_Severity'] = df['Claim_Severity'].fillna(0)

# 2. Create new feature: Tenure_Group 
# 'New' (<2 yrs), 'Mid' (2–5 yrs), 'Long' (>5 yrs)
conditions = [
    df['Policy_Tenure_Yrs'] < 2,
    (df['Policy_Tenure_Yrs'] >= 2) & (df['Policy_Tenure_Yrs'] <= 5),
    df['Policy_Tenure_Yrs'] > 5
]
choices = ['New', 'Mid', 'Long']
df['Tenure_Group'] = np.select(conditions, choices, default='Unknown')

# 3. Create new feature: High_Value 
# 1 if Customer_Lifetime_Value_MYR > median, else 0
median_clv = df['Customer_Lifetime_Value_MYR'].median()
df['High_Value'] = (df['Customer_Lifetime_Value_MYR'] > median_clv).astype(int)

# 4. Encode categorical variables
# Identify categorical columns (excluding 'PolicyID' as it's just a unique identifier)
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
if 'PolicyID' in cat_cols:
    cat_cols.remove('PolicyID')

# One-hot encode using pandas (drop_first=True avoids multicollinearity dummy variable traps)
df_encoded = pd.get_dummies(df.drop(columns=['PolicyID']), columns=cat_cols, drop_first=True)

# 5. Normalize numeric features
# Grab remaining numeric columns (excluding our target 'Churn' and new binary 'High_Value')
num_cols = df_encoded.select_dtypes(include=['int64', 'float64', 'int32']).columns.tolist()
for col in ['Churn', 'High_Value']:
    if col in num_cols:
        num_cols.remove(col)

# Apply MinMaxScaler to scale values between 0 and 1
scaler = MinMaxScaler()
df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])

print("Preprocessing complete. Final dataset shape:", df_encoded.shape)
print(df_encoded.head())

# Question 3
# Handling imbalanced data
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# 1. Define X (features) & y (target of prediction)
X = df_encoded.drop(columns=['Churn'])
y = df_encoded['Churn']

# 2. Train-test split before SMOTE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 3. Check distribution before SMOTE
print("\nClass distribution BEFORE SMOTE (Training Data):")
print(y_train.value_counts())

# Extra: Imbalance Ratio (No.3 in % form)
print("\nImbalance Ratio:")
print(y_train.value_counts(normalize=True) * 100)

# 4. Apply SMOTE
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

# 5. Check distribution after SMOTE
print("\nClass distribution AFTER SMOTE (Training Data):")
print(y_train_balanced.value_counts())

# Extra: Comparison table before and after
before = y_train.value_counts()
after = y_train_balanced.value_counts()

comparison = pd.DataFrame({
    "Before_SMOTE": before,
    "After_SMOTE": after
})

print(comparison)

# 6. Plot distribution before and after 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Before Plot
sns.countplot(ax=axes[0], x=y_train, palette='viridis', legend=False)
axes[0].set_title('Churn Distribution (Before Oversampling)')
axes[0].set_xlabel('Churn')
axes[0].set_ylabel('Count')

# After Plot
sns.countplot(ax=axes[1], x=y_train_balanced, palette='viridis', legend=False)
axes[1].set_title('Churn Distribution (After Oversampling)')
axes[1].set_xlabel('Churn')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.show()

# Question 4
# Model Development
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Model 1: Logistic Regression

# Base Model
logreg_base = LogisticRegression(random_state=42, max_iter=1000)
logreg_base.fit(X_train_balanced, y_train_balanced)
y_pred_logreg_base = logreg_base.predict(X_test)
print(f"Base Accuracy: {accuracy_score(y_test, y_pred_logreg_base):.4f}")

# Hyperparameter Change: C, Regularization
logreg_tuned = LogisticRegression(C=0.1, class_weight={0: 1, 1: 3.3}, random_state=42, max_iter=1000)
logreg_tuned.fit(X_train_balanced, y_train_balanced)
y_pred_logreg_tuned = logreg_tuned.predict(X_test)
print(f"Tuned Accuracy (C=0.1): {accuracy_score(y_test, y_pred_logreg_tuned):.4f}")

# Extra: Feature Importance (Tuned model)
coef_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Coefficient': logreg_tuned.coef_[0]
})

coef_df = coef_df.sort_values(
    by='Coefficient',
    key=abs,
    ascending=False
)

print(coef_df.head(5))

top10 = coef_df.head(5)

plt.figure(figsize=(8,6))
sns.barplot(
    data=top10,
    x='Coefficient',
    y='Feature'
)

plt.title('Top 5 Factors Influencing Churn (Logistic Regression)')
plt.show()

# Model 2: Decision Tree

# Base Model
dt_base = DecisionTreeClassifier(random_state=42)
dt_base.fit(X_train_balanced, y_train_balanced)
y_pred_dt_base = dt_base.predict(X_test)
print(f"Base Accuracy: {accuracy_score(y_test, y_pred_dt_base):.4f}")

# Hyperparameter Change: max_depth, Tree depth
dt_tuned = DecisionTreeClassifier(max_depth=5, class_weight={0: 1, 1: 1.9},random_state=42)
dt_tuned.fit(X_train_balanced, y_train_balanced)
y_pred_dt_tuned = dt_tuned.predict(X_test)
print(f"Tuned Accuracy (max_depth=5): {accuracy_score(y_test, y_pred_dt_tuned):.4f}")

# Extra: Decision Tree Plot (Tuned model)
from sklearn.tree import plot_tree

plt.figure(figsize=(40, 20))

plot_tree(
    dt_tuned,
    feature_names=X.columns.tolist(),
    class_names=['Retain', 'Churn'],
    filled=True,
    fontsize=10,    
    rounded=True
)

plt.title('Decision Tree Flowchart (Max Depth = 5)', fontsize=24)

plt.show()

# Save plot: plt.savefig("Decision_Tree_HighRes.png", dpi=300, bbox_inches='tight')

# Model 3: Random Forest

from sklearn.ensemble import RandomForestClassifier

# Base Model
rf_base = RandomForestClassifier(random_state=42)
rf_base.fit(X_train_balanced, y_train_balanced)
y_pred_rf_base = rf_base.predict(X_test)
print(f"Base Accuracy: {accuracy_score(y_test, y_pred_rf_base):.4f}")

# Hyperparameter Change: n_estimators and max_depth
rf_tuned = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight={0: 1, 1: 3}, random_state=42)
rf_tuned.fit(X_train_balanced, y_train_balanced)
y_pred_rf_tuned = rf_tuned.predict(X_test)
print(f"Tuned Accuracy: {accuracy_score(y_test, y_pred_rf_tuned):.4f}")

# Feature Importance (EXTRA)
importance_df = pd.DataFrame({'Feature': X_train.columns,'Importance': rf_tuned.feature_importances_})
importance_df = importance_df.sort_values(by='Importance', ascending=False)
print(importance_df.head(10))
top10_rf = importance_df.head(10)

plt.figure(figsize=(8,6))
sns.barplot(data=top10_rf,x='Importance',y='Feature')
plt.title('Top 5 Important Features (Random Forest)')
plt.show()

# Extra: Overall comparison of base model vs tuned model
comparison_model = pd.DataFrame({
    'Model': [
        'Logistic Base',
        'Logistic Tuned',
        'Decision Tree Base',
        'Decision Tree Tuned',
        'Random Forest Base',
        'Random Forest Tuned'
    ],
    'Accuracy': [
        accuracy_score(y_test, y_pred_logreg_base),
        accuracy_score(y_test, y_pred_logreg_tuned),
        accuracy_score(y_test, y_pred_dt_base),
        accuracy_score(y_test, y_pred_dt_tuned),
        accuracy_score(y_test, y_pred_rf_base),
        accuracy_score(y_test, y_pred_rf_tuned)
    ]
})

print(comparison_model)

# Q5
# Model Evaluation (accuracy, recall, roc_auc)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, 
    recall_score, 
    roc_auc_score, 
    confusion_matrix, 
    roc_curve, 
    auc
)

# 1. Evaluation Metrics Table
evaluation_results = pd.DataFrame({
    'Model': [
        'Logistic Regression (Tuned)',
        'Decision Tree (Tuned)',
        'Random Forest (Tuned)',
        'Logistic Regression (Base)',
        'Decision Tree (Base)',
        'Random Forest (Base)'
    ],
    'Accuracy': [
        accuracy_score(y_test, y_pred_logreg_tuned),
        accuracy_score(y_test, y_pred_dt_tuned),
        accuracy_score(y_test, y_pred_rf_tuned), 
        accuracy_score(y_test, y_pred_logreg_base),
        accuracy_score(y_test, y_pred_dt_base),
        accuracy_score(y_test, y_pred_rf_base)
    ],
    'Recall': [
        recall_score(y_test, y_pred_logreg_tuned),
        recall_score(y_test, y_pred_dt_tuned),
        recall_score(y_test, y_pred_rf_tuned),    
        recall_score(y_test, y_pred_logreg_base),
        recall_score(y_test, y_pred_dt_base),
        recall_score(y_test, y_pred_rf_base)
    ],
    'ROC_AUC': [
        roc_auc_score(y_test, logreg_tuned.predict_proba(X_test)[:,1]),
        roc_auc_score(y_test, dt_tuned.predict_proba(X_test)[:,1]),
        roc_auc_score(y_test, rf_tuned.predict_proba(X_test)[:,1]), 
        roc_auc_score(y_test, logreg_base.predict_proba(X_test)[:,1]),
        roc_auc_score(y_test, dt_base.predict_proba(X_test)[:,1]),
        roc_auc_score(y_test, rf_base.predict_proba(X_test)[:,1])
    ]
})

print("--- Evaluation Results ---")
print(evaluation_results)


# 2. Confusion Matrices
# Logistic Regression (Base)
cm_logreg1 = confusion_matrix(y_test, y_pred_logreg_base)
tn, fp, fn, tp = cm_logreg1.ravel()
labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"],[f"FN\n{fn}", f"TP\n{tp}"]])
plt.figure(figsize=(6,5))
sns.heatmap(cm_logreg1,annot=labels,fmt='',cmap='Blues',cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],yticklabels=['Actual 0', 'Actual 1'])
plt.title('Logistic Regression Confusion Matrix (Base)')
plt.show()

# Logistic Regression (Tuned)
cm_logreg = confusion_matrix(y_test, y_pred_logreg_tuned)
tn, fp, fn, tp = cm_logreg.ravel()
labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"],[f"FN\n{fn}", f"TP\n{tp}"]])
plt.figure(figsize=(6,5))
sns.heatmap(cm_logreg,annot=labels,fmt='',cmap='Blues',cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],yticklabels=['Actual 0', 'Actual 1'])
plt.title('Logistic Regression Confusion Matrix (Tuned)')
plt.show()

# Decision Tree (Base)
cm_dt1 = confusion_matrix(y_test, y_pred_dt_base)
tn, fp, fn, tp = cm_dt1.ravel()
labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"],[f"FN\n{fn}", f"TP\n{tp}"]])
plt.figure(figsize=(6,5))
sns.heatmap(cm_dt1,annot=labels,fmt='',cmap='Oranges',cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],yticklabels=['Actual 0', 'Actual 1'])
plt.title('Decision Tree Confusion Matrix (Base)')
plt.show()

# Decision Tree (Tuned)
cm_dt = confusion_matrix(y_test, y_pred_dt_tuned)
tn, fp, fn, tp = cm_dt.ravel()
labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"],[f"FN\n{fn}", f"TP\n{tp}"]])
plt.figure(figsize=(6,5))
sns.heatmap(cm_dt,annot=labels,fmt='',cmap='Oranges',cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],yticklabels=['Actual 0', 'Actual 1'])
plt.title('Decision Tree Confusion Matrix (Tuned)')
plt.show()

# Random Forest (Base)
cm_rf1 = confusion_matrix(y_test, y_pred_rf_base)
tn, fp, fn, tp = cm_rf1.ravel()
labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"],[f"FN\n{fn}", f"TP\n{tp}"]])
plt.figure(figsize=(6,5))
sns.heatmap(cm_rf1,annot=labels,fmt='',cmap='Purples',cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],yticklabels=['Actual 0', 'Actual 1'])
plt.title('Random Forest Confusion Matrix (Base)')
plt.show()

# Random Forest (Tuned)
cm_rf = confusion_matrix(y_test, y_pred_rf_tuned)
tn, fp, fn, tp = cm_rf.ravel()
labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"],[f"FN\n{fn}", f"TP\n{tp}"]])
plt.figure(figsize=(6,5))
sns.heatmap(cm_rf,annot=labels,fmt='',cmap='Purples',cbar=False,
            xticklabels=['Predicted 0', 'Predicted 1'],yticklabels=['Actual 0', 'Actual 1'])
plt.title('Random Forest Confusion Matrix (Tuned)')
plt.show()



# 3. ROC Curves Comparison

# Logistic Regression
fpr_logreg, tpr_logreg, _ = roc_curve(y_test, logreg_tuned.predict_proba(X_test)[:,1])
auc_logreg = auc(fpr_logreg, tpr_logreg)

# Decision Tree
fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_tuned.predict_proba(X_test)[:,1])
auc_dt = auc(fpr_dt, tpr_dt)

# Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_tuned.predict_proba(X_test)[:,1])  # Fixed: Using rf_tuned
auc_rf = auc(fpr_rf, tpr_rf)

# Plot ROC Curves
plt.figure(figsize=(8, 6))
plt.plot(fpr_logreg, tpr_logreg, label=f'Logistic Regression (AUC = {auc_logreg:.3f})')
plt.plot(fpr_dt, tpr_dt, label=f'Decision Tree (AUC = {auc_dt:.3f})')
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc_rf:.3f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray') # Diagonal reference line

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison (Tuned Models)')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.show()
