# Employee Attrition Prediction — V1

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3.0-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-green)
![Version](https://img.shields.io/badge/Version-1.0-lightgrey)

## Project Overview

The Employee Attrition Prediction Dashboard is an end-to-end machine learning project designed to estimate employee attrition probability using workforce-related behavioural and organisational factors.

The project combines exploratory data analysis, data preprocessing, machine learning, probability-based risk classification, and interactive workforce visualisations through a Streamlit dashboard.

This repository represents the baseline implementation (V1) of the Employee Attrition Prediction project.

## Live Application

[Launch Employee Attrition Prediction Dashboard](https://employee-attrition-project-t3lxhyhtvyrzsyerwth2ht.streamlit.app/)

## Business Problem

Employee attrition can affect organisational productivity, recruitment costs, employee morale, and workforce stability.

This project explores how machine learning can identify patterns associated with employee attrition and demonstrate potential applications of predictive analytics in workforce retention.

## Project Objectives

- Analyse employee-related factors associated with attrition.
- Develop and evaluate binary classification models.
- Estimate employee attrition probability.
- Categorise employees into predefined risk levels.
- Visualise employee characteristics against workforce distributions.
- Provide rule-based employee retention recommendations.
- Establish a baseline for future model improvements.

## Key Features

- Interactive Streamlit dashboard
- Real-time attrition probability estimation
- Probability-based risk classification
- Employee position analysis
- Five interactive workforce visualisation tabs
- Rule-based retention recommendations
- Model information and prediction workflow
- Portable project structure
- Cached model and dataset loading

## Application Screenshots

### About Page

![About Page](assets/screenshots/about_page.jpg)

### Prediction Dashboard

![Prediction Dashboard](assets/screenshots/prediction_dashboard.jpg)

## Dataset

The project uses the HR Employee Attrition dataset containing employee demographic, professional, and organisational information.

| Attribute | Description |
|---|---|
| Total records | 1,470 |
| Original features | 35 columns, including target |
| Target variable | Attrition |
| Problem type | Binary classification |
| Employees who stayed | 1,233 |
| Employees who left | 237 |

The dataset exhibits significant class imbalance, with approximately 83.88% of employees belonging to the non-attrition class and 16.12% belonging to the attrition class.

## Features Used for Prediction

The deployed model uses six input features.

| Feature | Description |
|---|---|
| Age | Employee age |
| MonthlyIncome | Monthly employee income |
| YearsAtCompany | Employment duration |
| JobSatisfaction | Job satisfaction rating |
| WorkLifeBalance | Work-life balance rating |
| OverTime_Yes | Binary overtime indicator |

## Machine Learning Workflow

```mermaid
flowchart TD
    A[HR Employee Attrition Dataset] --> B[Data Exploration and Analysis]
    B --> C[Data Preprocessing]
    C --> D[Feature Selection and Encoding]
    D --> E[Train-Test Split]
    E --> F[Balanced Random Forest]
    E --> G[Logistic Regression]
    F --> H[Model Evaluation]
    G --> H
    H --> I[Logistic Regression Model Export]
    I --> J[Streamlit Dashboard]
    J --> K[Attrition Probability]
    K --> L[Risk Classification]
    L --> M[Workforce Analysis and Recommendations]
```

## Model Development

Two machine learning algorithms were evaluated during the original experiment:

- Random Forest Classifier with balanced class weights
- Logistic Regression

The dataset was divided into training and testing subsets using an 80:20 split with a random state of 42.

Logistic Regression was selected for the original dashboard implementation based on its higher observed accuracy and probability-based prediction capability.

## Model Evaluation

The following results are retained from the original training notebook.

| Evaluation Metric | Balanced Random Forest | Logistic Regression |
|---|---:|---:|
| Accuracy | 84.35% | 86.39% |
| Attrition Precision | 29.41% | 33.33% |
| Attrition Recall | 12.82% | 2.56% |
| Attrition F1-Score | 17.86% | 4.76% |

### Logistic Regression Confusion Matrix

| Actual / Predicted | Non-Attrition | Attrition |
|---|---:|---:|
| Non-Attrition | 253 | 2 |
| Attrition | 38 | 1 |

Although Logistic Regression achieved an accuracy of 86.39%, it identified only one of the 39 actual attrition cases at its default classification threshold.

An always-non-attrition classifier would achieve approximately 86.73% accuracy on the same test set.

This demonstrates why accuracy alone is insufficient when evaluating classification models on imbalanced datasets.

## Risk Classification

The dashboard uses the predicted attrition probability to assign predefined risk categories.

| Risk Level | Predicted Probability |
|---|---|
| Low Risk | 0% to 10% |
| Medium Risk | Above 10% to 20% |
| High Risk | Above 20% |

These thresholds are heuristic and were not statistically optimised or independently validated.

## Employee Position Analysis

The dashboard compares the selected employee's characteristics with historical workforce distributions across five categories:

- Age
- Monthly Income
- Years at Company
- Job Satisfaction
- Work-Life Balance

The visualisations distinguish employees who stayed from employees who left and highlight the current employee's position using a vertical reference line.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualisation | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Serialisation | Pickle |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## Repository Structure

```text
EMPLOYEE-ATTRITION-PROJECT/
│
├── assets/
│   ├── logo.png
│   └── screenshots/
│       ├── about_page.jpg
│       └── prediction_dashboard.jpg
│
├── data/
│   └── HR-Employee-Attrition.csv
│
├── models/
│   └── model.pkl
│
├── notebooks/
│   └── EDA.ipynb
│
├── .gitattributes
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
└── runtime.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rajesh5792/EMPLOYEE-ATTRITION-PROJECT.git
cd EMPLOYEE-ATTRITION-PROJECT
```

### 2. Create a Virtual Environment

Python 3.10 is recommended for compatibility with the original trained model.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser at:

```text
http://localhost:8501
```

## Training Notebook

The original exploratory data analysis, preprocessing, model development, and evaluation workflow is available in:

[EDA and Model Development Notebook](notebooks/EDA.ipynb)

The notebook retains historical experimental outputs. Model export is disabled by default to protect the original deployed model.

The application can be executed directly using the existing trained model without retraining.

## Model Limitations

- Significant class imbalance in the original dataset.
- Low recall for the minority attrition class.
- Limited feature selection.
- No feature scaling in the original training workflow.
- Heuristic risk classification thresholds.
- No independent probability calibration assessment.
- No external dataset validation.
- Rule-based recommendations rather than causal explanations.

This project is intended for educational and portfolio demonstration purposes. It should not be used as an automated employee evaluation or employment decision-making system.

## Project Evolution — Version 2

The limitations identified in V1 motivated the development of an improved experimental machine learning project.

Version 2 focuses on:

- Class imbalance analysis
- Expanded model comparison
- Decision threshold optimisation
- Minority-class performance evaluation
- Probability reliability analysis
- Interactive threshold experimentation
- Detailed experimental findings and limitations

### Employee Attrition Lab — V2

[View V2 GitHub Repository](https://github.com/rajesh5792/EMPLOYEE-ATTRITION-PROJECT---v2)

[Launch V2 Live Application](https://employee-attrition-lab-v2.streamlit.app/)

V1 is retained as the original baseline to demonstrate the progression from a conventional classification dashboard to a more comprehensive machine learning experimental study.

## Author

**Rajesh Kannan**

Computer Science and Engineering Graduate

Python | Machine Learning | Data Science | Backend Development

- [GitHub](https://github.com/rajesh5792)
- [LinkedIn](https://www.linkedin.com/in/rajesh-kannan-sd/)