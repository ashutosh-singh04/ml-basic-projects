Let's move to **Project 2: Student Performance Prediction using Multiple Linear Regression**.

In Project 1, we used house features to predict house prices. Now we'll work with student data and predict a student's final academic grade based on factors such as study time, attendance-related indicators, family background, and lifestyle.

This project introduces an important practical skill: **working with categorical features**, not just numerical data.

# Project 2 — Student Performance Prediction

(Regression) (Beginner → Intermediate) (Scikit-learn)

## 1. Project objective

Build a machine learning model that predicts a student's final mathematics grade (`G3`) using information about their academic performance and personal circumstances.

**Problem statement:**

> Can we estimate a student's final grade using information available before their final examination?

We'll use Multiple Linear Regression because we have several input features contributing to one numerical prediction.

### What you'll learn

- Multiple Linear Regression in practice.
- Numerical vs categorical features.
- One-hot encoding.
- Feature preprocessing using `ColumnTransformer`.
- Why data leakage matters.
- Model evaluation and coefficient interpretation.
- Comparing different feature combinations.

## 2. Dataset

We'll use the UCI Student Performance dataset.

**Student Performance Dataset**

UCI Machine Learning Repository

Open dataset

For this project, download `student-mat.csv`.

- Each row represents a student.
- It contains academic, demographic and social information.
- The final mathematics grade (`G3`) is our target.
- Grades range from 0 to 20.

Some useful columns:

| Feature     | Meaning                          |
| ----------- | -------------------------------- |
| `studytime` | Weekly study time category       |
| `failures`  | Previous class failures          |
| `absences`  | Number of school absences        |
| `freetime`  | Free time after school           |
| `health`    | Current health status            |
| `internet`  | Internet access at home          |
| `schoolsup` | Extra educational support        |
| `higher`    | Wants to pursue higher education |
| `G1`, `G2`  | First and second-period grades   |
| `G3`        | Final grade (target)             |

**Important experiment:** We'll initially exclude `G1` and `G2`. They are strongly related to the final grade, but including them means we're predicting the final grade using earlier grades. Our main objective is to investigate prediction using other available student information.

## 3. Project folder

```
student-performance-prediction/
│
├── student-mat.csv
├── student_performance.ipynb
└── README.md
```

Install the libraries:

```
pip install pandas numpy matplotlib seaborn scikit-learn
```

## 4. Step 1 — Import libraries and load data

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_splitfrom sklearn.linear_model import LinearRegressionfrom sklearn.compose import ColumnTransformerfrom sklearn.preprocessing import OneHotEncoderfrom sklearn.pipeline import Pipelinefrom sklearn.impute import SimpleImputerfrom sklearn.metrics import (    mean_absolute_error,    mean_squared_error,    r2_score)
```

Load the dataset:

```
df = pd.read_csv("student-mat.csv", sep=";")print(df.head())print("Dataset shape:", df.shape)df.info()
```

**Why `sep=";"`?**

Unlike the previous house dataset, this CSV uses semicolons to separate columns. If you omit this argument, Pandas may read the entire row as one column.

## 5. Step 2 — Explore the dataset

```
print("Dataset shape:", df.shape)print("\nMissing values:")print(df.isnull().sum())print("\nDuplicate rows:")print(df.duplicated().sum())print("\nStatistical summary:")print(df.describe())
```

Check the target:

```
print(df["G3"].describe())sns.histplot(df["G3"], bins=20, kde=True)plt.title("Distribution of Final Student Grades")plt.xlabel("Final Grade")plt.ylabel("Number of Students")plt.show()
```

Questions to investigate:

1. Are most students getting low, medium or high grades?
2. Are there students with a grade of zero?
3. Is the target distribution balanced or concentrated around certain values?

## 6. Step 3 — Understand numerical and categorical features

This is one of the most important differences from Project 1.

In the previous project, most input features were numerical. Here, we have features such as:

- `sex`: F / M
- `school`: GP / MS
- `internet`: yes / no
- `higher`: yes / no

A machine learning model cannot directly interpret text categories as numerical relationships.

For example, assigning:

```
Internet: No = 0
Internet: Yes = 1
```

is reasonable for a binary variable, but assigning arbitrary numbers to categories such as school or guardian can create misleading numerical relationships.

We'll use **One-Hot Encoding**.

First, separate features and target:

```
X = df.drop(columns=["G3", "G1", "G2"])y = df["G3"]print("Feature shape:", X.shape)print("Target shape:", y.shape)
```

Now identify numerical and categorical columns:

```
numerical_features = X.select_dtypes(    include=["int64", "float64"]).columns.tolist()categorical_features = X.select_dtypes(    include=["object"]).columns.tolist()print("Numerical features:")print(numerical_features)print("\nCategorical features:")print(categorical_features)
```

**Why exclude `G1` and `G2`?**

This is a deliberate modeling decision, not a universal rule. We'll later build another model including them and compare the results.

## 7. Step 4 — Exploratory Data Analysis

Let's investigate relationships between features and final grades.

**Study time vs final grade**

```
plt.figure(figsize=(8, 5))sns.boxplot(    data=df,    x="studytime",    y="G3")plt.title("Study Time vs Final Grade")plt.xlabel("Study Time")plt.ylabel("Final Grade")plt.show()
```

**Absences vs final grade**

```
plt.figure(figsize=(8, 5))sns.scatterplot(    data=df,    x="absences",    y="G3")plt.title("Absences vs Final Grade")plt.xlabel("Absences")plt.ylabel("Final Grade")plt.show()
```

**Previous failures vs final grade**

```
sns.boxplot(    data=df,    x="failures",    y="G3")plt.title("Previous Failures vs Final Grade")plt.show()
```

Think about these questions:

- Does more study time appear associated with higher grades?
- Do more absences appear associated with lower grades?
- Does previous academic failure have a relationship with final grades?

Remember: these charts show associations, not proof of causation.

## 8. Step 5 — Split the dataset

```
X_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.20,    random_state=42)print("Training samples:", X_train.shape[0])print("Testing samples:", X_test.shape[0])
```

We'll use 80% of the data for training and 20% for testing.

## 9. Step 6 — Preprocessing and Multiple Linear Regression

This is the main part of our project.

We'll build two preprocessing paths:

- Numerical features: fill missing values using the median.
- Categorical features: fill missing values using the most frequent value, then apply one-hot encoding.

```
numerical_transformer = Pipeline([    ("imputer", SimpleImputer(strategy="median"))])categorical_transformer = Pipeline([    ("imputer", SimpleImputer(strategy="most_frequent")),    ("encoder", OneHotEncoder(handle_unknown="ignore"))])
```

Combine them:

```
preprocessor = ColumnTransformer([    ("num", numerical_transformer, numerical_features),    ("cat", categorical_transformer, categorical_features)])
```

Create the complete model:

```
model = Pipeline([    ("preprocessor", preprocessor),    ("regressor", LinearRegression())])
```

Train:

```
model.fit(X_train, y_train)print("Model training completed!")
```

**What's happening here?**

The pipeline automatically:

1. Learns numerical imputation values from training data.
2. Learns categorical encoding categories from training data.
3. Transforms the input features.
4. Trains the Linear Regression model.

This also helps prevent preprocessing data leakage from the test set.

## 10. Step 7 — Generate predictions

```
y_pred = model.predict(X_test)comparison = pd.DataFrame({    "Actual Grade": y_test.values,    "Predicted Grade": y_pred})print(comparison.head(10))
```

For example, if the actual grade is 15 and the prediction is 13.5, the prediction error is 1.5 grade points.

## 11. Step 8 — Evaluate the model

```
mae = mean_absolute_error(y_test, y_pred)mse = mean_squared_error(y_test, y_pred)rmse = np.sqrt(mse)r2 = r2_score(y_test, y_pred)print("Model Evaluation")print("------------------------")print("MAE:", round(mae, 3))print("MSE:", round(mse, 3))print("RMSE:", round(rmse, 3))print("R2 Score:", round(r2, 3))
```

Interpretation:

| Metric | What it tells us                                       |
| ------ | ------------------------------------------------------ |
| MAE    | Average absolute prediction error in grade points      |
| MSE    | Average squared prediction error                       |
| RMSE   | Error in grade points, penalizing larger errors        |
| R²     | How much variation in grades is explained by the model |

Don't worry about achieving a particular score yet. First understand how the model performs and why.

## 12. Step 9 — Visualize predictions

```
plt.figure(figsize=(7, 6))plt.scatter(y_test, y_pred, alpha=0.6)plt.plot(    [0, 20],    [0, 20],    "r--")plt.xlabel("Actual Grade")plt.ylabel("Predicted Grade")plt.title("Actual vs Predicted Grades")plt.show()
```

The red dashed line represents perfect predictions. Points closer to this line indicate more accurate predictions.

## 13. Experiments — Where real learning happens

Once your first model works, perform these experiments.

**Experiment 1 — Study time only**

Train a model using only `studytime`. Compare it against the model using all selected features.

---

**Experiment 2 — Academic history**

Add `G1` and `G2` back into the features. Compare the scores.

Ask yourself: why does performance change?

---

**Experiment 3 — Feature selection**

Remove `absences`, `failures`, or other features one at a time. Observe the impact on MAE and R².

---

**Experiment 4 — Baseline comparison**

Compare Linear Regression against a model that always predicts the average training grade.

```
from sklearn.dummy import DummyRegressorbaseline = DummyRegressor(strategy="mean")baseline.fit(X_train, y_train)baseline_pred = baseline.predict(X_test)print(    "Baseline MAE:",    mean_absolute_error(y_test, baseline_pred))print(    "Linear Regression MAE:",    mean_absolute_error(y_test, y_pred))
```

## 14. Your project completion checklist

**Project 2 progress**

# %

of  completed. This tracker is local to this conversation.

---

## What I want you to understand from this project

Project 1 introduced basic regression. Project 2 introduces a more realistic machine learning workflow.

The key concepts are:

1. Multiple input variables can contribute to one prediction.
2. Real-world datasets contain both numerical and categorical data.
3. Preprocessing is an essential part of model development.
4. Feature selection affects model performance.
5. A good evaluation requires comparison against a baseline.
6. Better prediction scores do not automatically mean a better real-world model.

**Your next step:** Download `student-mat.csv`, load it into your notebook, and complete Steps 1–4 first. Share your dataset shape, column types and EDA observations with me. We'll review them before moving into model training.