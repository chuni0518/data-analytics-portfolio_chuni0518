# insurance-policyholder-churn-prediction
Machine learning project for insurance policyholder churn prediction using Logistic Regression, Decision Tree and Random Forest, with SMOTE, hyperparameter tuning and model evaluation to support proactive customer retention.

## Insurance Policyholder Churn Prediction Using Machine Learning

## 1. Project Overview

This project focuses on developing a machine learning-based predictive model to identify insurance policyholders who are at risk of cancelling or lapsing their insurance policies.

Customer churn is a significant challenge in the insurance industry as losing existing policyholders results in reduced future premium income and increased customer acquisition costs. This project aims to help insurance companies move from reactive retention strategies towards proactive, data-driven decision-making.

The analysis uses a dataset consisting of **10,000 policyholders and 48 features** to explore customer characteristics, identify potential churn drivers and develop predictive models.

## 2. Project Objectives

1. Develop an early churn prediction model to identify policyholders at high risk of cancellation.
2. Identify key factors associated with customer churn through exploratory data analysis and feature importance analysis.
3. Provide actionable business recommendations to support customer retention strategies.

## 3. Tools & Technologies

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualisation:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Imbalanced Data Handling:** SMOTE (Imbalanced-learn)
- **Algorithms:** Logistic Regression, Decision Tree, Random Forest
- **Development Environment:** Jupyter Notebook

## 4. Project Methodology

The project follows these analytical steps:

1. **Exploratory Data Analysis (EDA):** Examine customer characteristics, churn distribution, numerical variables and correlation patterns.
2. **Data Preprocessing:** Handle missing values, remove irrelevant identifiers, encode categorical variables and normalise numerical features.
3. **Feature Engineering:** Create tenure groups and customer lifetime value indicators.
4. **Handling Imbalanced Data:** Apply SMOTE to the training dataset to address the imbalance between churn and non-churn customers.
5. **Model Development:** Develop baseline and tuned versions of Logistic Regression, Decision Tree and Random Forest.
6. **Model Evaluation:** Compare model performance using Accuracy, Recall, ROC-AUC, confusion matrices and ROC curves.
7. **Business Recommendations:** Translate analytical findings into actionable customer retention strategies.

## 5. Model Performance & Results

Six models were developed and evaluated, covering the baseline and tuned versions of three machine learning algorithms.

The Tuned Logistic Regression model was selected as the final model because it achieved the highest Recall of **50.14%**, correctly identifying 181 actual churners.

Recall was prioritised because failing to identify a potential churner could result in lost premium income and customer attrition.

Although the Tuned Decision Tree achieved a slightly higher ROC-AUC of 0.537 compared with 0.531 for Tuned Logistic Regression, Recall remained the primary selection criterion.

**Key Evaluation Results:**

| Model | Recall |
|---|---:|
| Logistic Regression (Tuned) | 50.14% |
| Random Forest (Tuned) | 48.48% |
| Decision Tree (Tuned) | 34.90% |

## 6. Key Findings

Exploratory Data Analysis identified several factors associated with policyholder churn:

- Higher annual insurance premiums.
- Longer claim settlement periods.
- Higher numbers of insurance claims.
- Shorter policy tenure.
- Lower No Claim Discount (NCD) percentages.

Feature importance analysis also highlighted vehicle categories, policy tenure and customer history as relevant predictive features.

## 7. Business Recommendations

- Deploy the Tuned Logistic Regression model as an early-warning system.
- Prioritise retention efforts towards policyholders with higher predicted churn risk.
- Introduce personalised renewal incentives and customer engagement campaigns.
- Improve claims processing efficiency to reduce customer dissatisfaction.
- Review premium pricing and provide flexible coverage options.
- Strengthen NCD programmes to encourage long-term customer loyalty.
- Monitor and retrain the predictive model periodically.

## 8. Project Limitations

The evaluated models demonstrated limited overall discrimination, with ROC-AUC values relatively close to 0.5. Therefore, further improvements could involve incorporating additional customer behavioural information, exploring advanced algorithms and optimising classification thresholds.

The model should be treated as a decision-support tool rather than a guarantee of future customer behaviour.

## 9. Project Deliverables

- Python scripts and Jupyter Notebook.
- Exploratory data analysis and visualisations.
- Machine learning model development and tuning.
- Model evaluation and comparison.
- Business insights and recommendations.

## 10. Author & Project Information

**Institution:** Asia Pacific University (APU)

**Programme:** Bachelor of Science (Honours) in Actuarial Science – Data Analytics Specialism

**Project Type:** Academic Group Project

**Module:** Advanced Predictive Analytics

**Topic:** Policy Lapse Prediction

---

*This project was developed for academic purposes to demonstrate the application of data analytics and machine learning in addressing customer retention challenges within the insurance industry.*
