# ML Projects


A collection of end-to-end Machine Learning projects built using Python, scikit-learn, XGBoost, and FastAPI.


This repository showcases practical implementations of machine learning algorithms on real-world datasets. Each project follows a complete machine learning workflow, from data preprocessing and model training to evaluation and API-based prediction.


---


## Repository Structure


```text
ml-projects/
│
├── marketing-campaignModel/
├── SalaryModel/
└── README.md

As I continue learning, this repository will grow with additional projects covering both regression and classification problems.

Machine Learning Workflow

Each project follows a structured pipeline:

Data Collection
Data Cleaning
Exploratory Data Analysis (EDA)
Feature Engineering
Train-Test Split
Feature Scaling / Encoding
Model Training
Hyperparameter Tuning
Model Evaluation
Model Saving
Prediction
API Deployment

The Marketing Campaign project also includes a FastAPI prediction API for serving the trained machine learning model.

The preprocessing steps and XGBoost model are combined into a single scikit-learn Pipeline and saved using joblib.

The saved pipeline is then loaded by the FastAPI application to make predictions on new customer data.

Prediction Flow
Client
  │
  ▼
FastAPI
  │
  ▼
Input Validation
  │
  ▼
Saved ML Pipeline
  │
  ├── Data Preprocessing
  │     ├── Missing Value Imputation
  │     └── Categorical Encoding
  │
  └── XGBoost Model
        │
        ▼
     Prediction
        │
        ▼
   JSON Response

The API provides a /predict endpoint that accepts customer information and returns the model's prediction and probability.

Example response:

{
    "prediction": 0,
    "probability": 0.00248
}
Running the API

Activate the virtual environment:

-source .venv/bin/activate

Start the FastAPI application using Uvicorn:

-python3 -m uvicorn src.main:app --reload

Technologies Used
Python
Pandas
NumPy
Scikit-learn
XGBoost
Joblib
FastAPI
Uvicorn
Goal

The objective of this repository is to apply machine learning concepts to real-world datasets while improving my understanding of:

Data Preprocessing
Feature Engineering
Model Selection
Hyperparameter Tuning
Model Evaluation
Machine Learning Pipelines
Model Serialization
API-based Model Deployment
Best Practices for Machine Learning Projects
Learning Journey

This repository is part of my journey toward becoming an AI Engineer.

I'm progressively moving from building standalone machine learning models toward building complete, production-oriented ML systems that include preprocessing, training, evaluation, model serialization, and API deployment.

New projects will be added regularly as I explore more machine learning algorithms and real-world applications.


