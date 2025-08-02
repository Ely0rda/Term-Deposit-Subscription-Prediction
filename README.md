# Term Deposit Subscription Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Predictive%20Modeling-brightgreen)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)

> A machine learning solution to predict customer subscription to bank term deposits using classification techniques.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Technical Implementation](#technical-implementation)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Skills Demonstrated](#skills-demonstrated)
- [Challenges Encountered](#challenges-encountered)
- [Future Work](#future-work)
- [Citation](#citation)
- [License](#license)

## Overview

This project implements a predictive modeling solution to determine whether a client will subscribe to a bank term deposit. Using data from direct marketing campaigns conducted by a Portuguese banking institution, the model aims to help banks optimize their marketing strategies by targeting customers most likely to subscribe, thereby increasing efficiency and reducing costs.

## Dataset

The dataset contains information from phone-based marketing campaigns of a Portuguese banking institution. It includes:

- **Size**: 45,211 records (full dataset)
- **Time period**: May 2008 to November 2010
- **Target variable**: Whether the client subscribed to a term deposit (yes/no)

### Feature Information

- **Client demographics**: age, job, marital status, education
- **Financial attributes**: default status, housing loan, personal loan, balance
- **Campaign details**: contact method, day, month, duration, campaign efforts
- **Previous campaigns**: days since last contact, number of contacts, outcome

## Features

1. **Data Preprocessing & Exploration**
   - Handling categorical variables through encoding
   - Feature engineering and scaling
   - Detailed exploratory data analysis
   
2. **Machine Learning Pipeline**
   - Implementation of classification algorithms
   - Hyperparameter tuning
   - Cross-validation strategy
   
3. **Model Tracking & Versioning**
   - MLflow integration for experiment tracking
   - Performance metrics logging
   - Model versioning

## Technical Implementation

### Tech Stack

- **Python** - Core programming language
- **Pandas & NumPy** - Data manipulation and analysis
- **Scikit-learn** - Machine learning algorithms and evaluation
- **MLflow** - Model lifecycle management
- **Jupyter Notebooks** - Development environment
- **Matplotlib & Seaborn** - Data visualization

### Architecture

The project follows a standard machine learning workflow:
1. Data acquisition and cleaning
2. Exploratory data analysis
3. Feature engineering and preprocessing
4. Model selection and training
5. Evaluation and optimization
6. Experiment tracking with MLflow

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Term-Deposit-Subscription-Prediction.git
cd Term-Deposit-Subscription-Prediction

# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

## Usage

To run the full analysis, open and execute the Jupyter notebook:

```bash
jupyter notebook term_deposit_prediction.ipynb
```

To train a specific model:

```python
# Example code for training a logistic regression model
import mlflow

# Set tracking URI with write permissions
mlflow.set_tracking_uri("sqlite:///mlruns.db")

# Prepare data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train and log with MLflow
with mlflow.start_run(run_name="Logistic Regression"):
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    # Log metrics
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("precision", precision_score(y_test, y_pred))
    mlflow.log_metric("recall", recall_score(y_test, y_pred))
    mlflow.log_metric("f1", f1_score(y_test, y_pred))
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
```

## Model Performance

The project evaluates several classification models:
- Logistic Regression
- Random Forest
- Gradient Boosting
- Support Vector Machines

Each model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Skills Demonstrated

- **Data Analysis**: Thorough exploratory data analysis to understand patterns and relationships
- **Feature Engineering**: Creation of relevant features to improve model performance
- **Machine Learning**: Implementation of multiple classification algorithms and evaluation techniques
- **MLOps**: Integration of MLflow for experiment tracking and model versioning
- **Python Programming**: Advanced use of Python data science stack (pandas, scikit-learn, etc.)
- **Problem Solving**: Addressing class imbalance and optimizing for business metrics
- **Communication**: Clear visualization and interpretation of model results

## Challenges Encountered

During this project, I faced and overcame several technical challenges:

- **MLflow Database Permissions**: Resolved SQLite readonly database errors by configuring proper write permissions for the tracking database
- **Class Imbalance**: Implemented appropriate techniques to handle the imbalanced distribution of the target variable
- **Feature Selection**: Identified the most relevant features to improve model performance while avoiding overfitting

## Future Work

- Implement more advanced algorithms like XGBoost and neural networks
- Develop a simple API to serve predictions
- Create a dashboard for visualizing model performance and insights
- Conduct cost-benefit analysis to quantify the business impact

## Citation

This dataset is publicly available for research. Please include this citation if you plan to use this database:

```
S. Moro, R. Laureano and P. Cortez. Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology. 
In P. Novais et al. (Eds.), Proceedings of the European Simulation and Modelling Conference - ESM'2011, pp. 117-121, 
Guimarães, Portugal, October, 2011. EUROSIS.
