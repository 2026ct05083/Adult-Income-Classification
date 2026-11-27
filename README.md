Adult Census Income Classification Using Machine Learning
a. Problem Statement

The objective of this project is to implement and compare five supervised machine learning classification algorithms using the Adult Census Income dataset.

The models predict whether an individual's annual income exceeds $50,000 based on demographic and employment-related attributes.

b. Dataset Description
Dataset: Adult Census Income Dataset
Source: UCI Machine Learning Repository
URL: https://archive.ics.uci.edu/dataset/2/adult
Original instances: 48,842
Features: 14
Target variable: Income
Classification: Binary classification

Target classes:

0: Income less than or equal to $50K
1: Income greater than $50K

Feature types:

Numerical features: 6
Categorical features: 8

Missing values were identified in workclass, occupation and native-country.

Original class distribution:

Income <=50K: 37,155
Income >50K: 11,687

The dataset contains class imbalance, with approximately 76.1% belonging to the lower-income category and 23.9% belonging to the higher-income category.

A total of 52 duplicate records were removed.

Final dataset size: 48,790 instances.

c. GitHub Repository Link

Repository URL: https://github.com/2026ct05083/Adult-Income-Classification

The repository contains:

Complete Python source code
requirements.txt
README.md
test_data.csv
Five saved machine learning models
Evaluation results
Graphical visualizations
Assignment PDF
d. Models Used and Evaluation
Data Preprocessing

The following preprocessing operations were performed:

Missing values were identified.
Numerical missing values were handled using median imputation.
Categorical missing values were handled using most-frequent imputation.
Categorical variables were encoded using OneHotEncoder.
Numerical variables were scaled using StandardScaler.
Duplicate records were identified and removed.
The dataset was divided into 80% training and 20% testing.
Stratified sampling was used to maintain class distribution.
Random seed was fixed at 42.
Preprocessing was fitted only on training data using Scikit-learn pipelines.
Model Configurations
Model	Configuration
Logistic Regression	max_iter=2000
Decision Tree	random_state=42
KNN	n_neighbors=5
Gaussian Naive Bayes	Default configuration
Random Forest	n_estimators=100
Model Comparison Table

The following values were obtained from the actual test dataset.

ML Model	Accuracy	AUC	Precision	Recall	F1	MCC
Logistic Regression	0.8520	0.9081	0.7304	0.6053	0.6620	0.5724
Decision Tree	0.8214	0.7587	0.6242	0.6378	0.6310	0.5132
KNN	0.8389	0.8667	0.6835	0.6092	0.6442	0.5420
Naive Bayes	0.5990	0.8174	0.3672	0.9336	0.5271	0.3736
Random Forest	0.8558	0.9050	0.
