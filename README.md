# Student Performance Prediction MLOps

An end-to-end Machine Learning project that predicts whether a student will pass or fail based on study hours, attendance, and previous score.

## Project Overview

This project uses Logistic Regression to predict student performance. The trained model is exposed through a Flask REST API.

## Features

- Data preprocessing using Pandas
- Logistic Regression model using Scikit-learn
- Model serialization using Joblib
- REST API using Flask
- API testing using Pytest
- Virtual environment for dependency management

## Input Features

The model uses:

- Study Hours
- Attendance
- Previous Score

## Prediction

The model returns:

- `pass`
- `fail`

## Project Structure

```text
student-performance-mlops/
│
├── data/
│   └── student_data.csv
│
├── model/
│   └── model.pkl
│
├── src/
│   └── train.py
│
├── tests/
│   └── test_api.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore