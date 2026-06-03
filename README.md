# Drug Performance Prediction App

This project is a simple machine learning web app that explores the relationship
between age and a drug performance score. It uses a small CSV dataset, trains a
polynomial regression model, and presents the result through an interactive
Streamlit dashboard.

The goal of this project is educational: it shows how a dataset can be loaded,
analyzed, modeled, and turned into a working web application.

## Project Overview

The app reads data from `Drugs_Performance.csv`, where each row contains:

- `Age`: the age value used as the input feature
- `Drugs_Perf`: the drug performance score used as the prediction target

After loading the data, the app trains a polynomial regression model and lets
the user select an age to see the predicted performance score. It also displays
basic dataset information, model metrics, the learned formula, and a simple
chart of age versus performance.

## Features

- Loads the dataset directly from the project folder
- Trains a polynomial regression model
- Shows model performance metrics such as R2, MAE, and RMSE
- Displays the learned model formula
- Provides an interactive age slider for predictions
- Includes a data preview and visualization
- Clearly explains that the app is for learning, not medical use

## Important Note

This project should not be used for real medical decisions.

The dataset is small and contains only two columns: age and performance score.
The performance score is almost exactly a mathematical function of age, so the
model can achieve a very high score. That makes it useful for learning machine
learning concepts, but it does not prove that the model is clinically valid.

Do not use this app for drug dosage, treatment planning, patient care, diagnosis,
or any healthcare decision.

## Files

```text
app.py                  Streamlit web application
Drug.ipynb              Notebook used for exploration and modeling
Drugs_Performance.csv   Dataset used by the app
requirements.txt        Python package requirements
README.md               Project documentation
```

## How To Run

Open PowerShell or a terminal in this project folder:

```text
D:\7th SEM
```

Then run:

```powershell
streamlit run app.py
```

After the app starts, open this URL in your browser:

```text
http://127.0.0.1:8501/
```

## Requirements

Install the required packages with:

```powershell
pip install -r requirements.txt
```

The main packages used are:

- pandas
- numpy
- scikit-learn
- streamlit

## What I Learned From This Project

This project demonstrates how a machine learning workflow moves from data to an
interactive application. It covers data loading, feature selection, model
training, evaluation, and deployment through a simple local dashboard.

It also shows why model results need to be interpreted carefully. A perfect or
near-perfect score does not always mean a model is useful in the real world. In
this case, the score is high because the dataset follows a very predictable
pattern.

## Future Improvements

To make this project stronger, the next step would be to use a real, properly
validated dataset with more meaningful features. For example, a realistic
healthcare model would need medically reviewed data, external validation, privacy
protection, and expert approval before it could be considered for real-world
use.
