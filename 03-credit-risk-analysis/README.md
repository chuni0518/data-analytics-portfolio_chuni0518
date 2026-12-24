# Credit Risk Analysis: Employment Duration and Credit Classification

## Project Overview

This project explores the relationship between employment duration and creditworthiness using statistical analysis and machine learning techniques.

Using a dataset of 6,000 observations and 21 variables, the analysis investigates how employment stability, property ownership and job categories relate to customers' credit classifications (good or bad).

The project also evaluates classification models to understand how employment-related factors contribute to credit risk prediction.

## Objectives & Analytical Approach

### 1. Employment Duration and Credit Classification

Investigated whether employment duration is associated with customers' creditworthiness.

Methods:
- Pie-Donut Chart to visualise credit class distributions across employment categories.
- Chi-Square Test to determine statistical association.
- Cramér's V to measure the strength of the relationship.

**Key Findings:**
- Employment duration has a statistically significant relationship with credit classification (p-value < 0.05).
- Cramér's V of 0.205 indicates a weak-to-moderate association.
- Longer employment duration generally corresponds to a higher proportion of good credit cases.

### 2. Property Ownership Among Unemployed Individuals

Investigated whether property ownership helps explain creditworthiness among unemployed individuals.

Methods:
- Filtered unemployed individuals from the dataset.
- Mosaic Plot to visualise property ownership and credit classification.
- Chi-Square Test to examine the statistical relationship.

**Key Findings:**
- Property ownership is significantly associated with credit classification among unemployed individuals (p-value = 0.00009301).
- Different property ownership categories show varying distributions of good and bad credit cases.
- Asset ownership may provide additional information when assessing the creditworthiness of unemployed applicants.

### 3. Employment Duration Across Different Job Categories

Examined whether the relationship between employment duration and credit classification varies across occupational groups.

Methods:
- Stacked Bar Chart to compare credit class distributions across employment duration and job categories.
- Logistic Regression to evaluate the relationship between employment-related variables and credit classification.
- Confusion Matrix to assess classification performance.

**Key Findings:**
- Longer employment duration generally corresponds to a higher proportion of good credit cases across several job categories.
- The logistic regression model achieved 61.67% accuracy.
- The model demonstrated moderate predictive performance, indicating that employment duration and job category alone may not sufficiently explain creditworthiness.

### 4. Logistic Regression Model Comparison

Compared models with different combinations of independent variables to evaluate improvements in model fit.

Methods:
- Developed logistic regression models with employment duration, property ownership, housing, job categories and other relevant variables.
- Used Likelihood Ratio Tests and ANOVA to compare model fit.

**Key Findings:**
- The expanded model achieved a lower residual deviance (7,362.8) compared with the simpler model (7,557.2).
- The ANOVA comparison indicated a statistically significant improvement in model fit (p-value < 0.05).
- Incorporating additional customer characteristics improved the explanatory power of the model.

### 5. Random Forest Classification and Feature Importance

Developed a Random Forest classification model incorporating multiple customer characteristics to predict credit classification.

Methods:
- Random Forest classification with 500 trees.
- Confusion Matrix for model evaluation.
- Feature Importance Analysis using Mean Decrease in Gini.

**Key Findings:**
- The Random Forest model achieved 98.83% accuracy on the test dataset.
- Sensitivity: 98.50%.
- Specificity: 99.17%.
- Checking status, credit amount and loan duration were among the most influential predictors.
- Employment was moderately ranked in feature importance, suggesting that it contributes to credit risk prediction but is less influential than several other financial variables.

## Tools & Technologies

| Category | Tools / Techniques |
|---|---|
| Programming Language | R |
| Development Environment | RStudio |
| Data Visualisation | ggplot2, Pie-Donut Charts, Mosaic Plots |
| Statistical Analysis | Chi-Square Test, Cramér's V |
| Statistical Modelling | Logistic Regression |
| Model Comparison | Likelihood Ratio Test, ANOVA |
| Machine Learning | Random Forest |
| Model Evaluation | Confusion Matrix, Accuracy, Sensitivity, Specificity |
| Feature Analysis | Mean Decrease in Gini |

## Skills Demonstrated

- Data Exploration and Visualisation
- Statistical Hypothesis Testing
- Categorical Data Analysis
- Logistic Regression Modelling
- Random Forest Classification
- Model Performance Evaluation
- Feature Importance Interpretation
- Translating Statistical Results into Business Insights

## Business Applications

The findings demonstrate how employment stability, occupational characteristics and asset ownership can provide additional information for credit risk assessment.

These insights may help financial institutions:
- Better understand customer credit profiles.
- Identify potential risk factors associated with loan applicants.
- Evaluate the contribution of different customer characteristics to creditworthiness.
- Support data-driven lending and credit risk management decisions.

## Project Information

- **Course:** Programming for Data Analysis (PFDA)
- **Institution:** Asia Pacific University (APU)
- **Project Type:** University Group Assignment
- **Individual Contribution:** Objective 2 – Employment Duration and Credit Classification
- **Programming Language:** R
