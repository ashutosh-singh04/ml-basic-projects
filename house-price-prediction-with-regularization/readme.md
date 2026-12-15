# **Project 4 — Ridge Regression: House Price Prediction with Regularization**

Now we're moving to an important concept in machine learning: **Regularization**.

In Project 1, we built a Linear Regression model to predict house prices. In this project, we'll revisit house price prediction, but with a different objective.

Instead of simply fitting a regression model, we'll investigate what happens when a model becomes too sensitive to its input features and how regularization can help control that complexity.

[aerial view of suburban houses (HDRi)](https://images.openai.com/static-rsc-4/WN4V3qiY9kdTn6fznb9kKZAs8hp-DjYvmOAOjg5H2z5wCE83SQURCVXtAOKlIyA7rHuLoJ-2oBQs-abLh_azAfFK0V_EGC8y0r0Un0G1oJNHPcEopg475v2vt2UkFYImA02gmHk0E6mgkXHaJb1R7Ia7rBPFPo6YCYAV8GT2EYmtiZ0-C01KKJQR4PtuCo6k?purpose=inline)

Regression

Intermediate

Ridge / L2 Regularization

## **1. Project objective**

Build a house price prediction model using:

1. Ordinary Linear Regression.
2. Ridge Regression with different regularization strengths.

Then compare their performance and understand how regularization affects model coefficients.

**Our central question:**

What happens when a model has many correlated features, and how can we prevent its coefficients from becoming unnecessarily large?

### **Learning outcomes**

By the end of this project, you'll understand:

- What overfitting means in regression.
- Why large model coefficients can be problematic.
- What regularization does.
- L1 vs L2 regularization (we'll focus on L2 here).
- The role of the hyperparameter `alpha`.
- Why feature scaling is important for Ridge Regression.
- How to compare models using training and testing performance.

## **2. Dataset**

We'll again use the King County House Sales dataset from Project 1.

[Waterfront home prices in Seattle up 50% or more in 2 years. Here's why](https://images.openai.com/static-rsc-4/hveztjqLvmaGWa_PXr3hhlz9_allxabWmdBVxvQmvkljyjZDXAt6dotKojW0XeiiJNvIbhm54zISDMvMG4L6OTl0tnKI0cRmH8ZUprBUE-U-UkXFeR1yJe1fRI_I_X3P2Q50skNfrR3xWfX2t_Rk7q2g7OryJ2ZeIVBV-CEIWJM?purpose=inline)

**House Sales Prediction Dataset**

Kaggle — King County, USA

[Download dataset](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction?utm_source=chatgpt.com)

Use the same `kc_house_data.csv` file if you still have it.

We'll predict `price` using numerical house characteristics.

## **3. Understand Ridge Regression**

First, recall the Linear Regression equation:

\\[ \hat{y}=b_0+b_1x_1+b_2x_2+\cdots+b_nx_n \\]

Linear Regression finds coefficients that minimize the sum of squared prediction errors.

\\[ MSE=\frac{1}{n}\sum\_{i=1}^{n}(y_i-\hat{y}\_i)^2 \\]

However, when features are highly correlated or the model is unnecessarily complex, coefficients can become unstable.

Ridge Regression adds a penalty to the objective:

\\[ J(\beta)= \sum\_{i=1}^{n}(y_i-\hat{y}\_i)^2 + \alpha\sum\_{j=1}^{p}\beta_j^2 \\]

Here:

- First term: prediction error.
- Second term: penalty on large coefficients.
- \\(\alpha\\): regularization strength.
- \\(\beta_j\\): model coefficients.

**Important:** Ridge Regression does not normally force coefficients to exactly zero. It shrinks them toward zero.

[The effect of L2-regularization](https://images.openai.com/static-rsc-4/UMQ-VRa7jqC7es15pwCm6a2dy5i50-mNCgAHrD3mbU1Q_9FASD7fY4ZfbbdKlk5ePURWWVqm6q-hszBRNmcSHl5sX9WQjqJ2MmLtlrcNDN-h_SqIg-MKm5gIlUr48TNEhczBFkQp7X4uj9MkY-25Z4Mo1H6m_ul4IWiSIoy6Ac0?purpose=inline)

[julienharbulot.com](https://julienharbulot.com/l2-regularization.html?utm_source=chatgpt.com)

### **Understanding alpha**

| Alpha | Effect                                   |
| ----- | ---------------------------------------- |
| 0     | Equivalent to ordinary Linear Regression |
| 0.01  | Very weak regularization                 |
| 1     | Moderate regularization                  |
| 10    | Stronger regularization                  |
| 100   | Much stronger regularization             |

These are illustrative values, not guaranteed optimal settings. The best value depends on the data and feature scaling.

## **4. Step 1 — Import libraries**

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_splitfrom sklearn.linear_model import LinearRegression, Ridgefrom sklearn.preprocessing import StandardScalerfrom sklearn.pipeline import Pipelinefrom sklearn.impute import SimpleImputerfrom sklearn.metrics import (    mean_absolute_error,    mean_squared_error,    r2_score)
```

New imports:

- `Ridge`: implements Ridge Regression.
- `StandardScaler`: standardizes numerical features.

Why do we need scaling? We'll explain this in Step 6.

## **5. Step 2 — Load and inspect the dataset**

```
df = pd.read_csv("kc_house_data.csv")print(df.head())print("Dataset shape:", df.shape)df.info()
```

Check data quality:

```
print("Missing values:")print(df.isnull().sum())print("\nDuplicate rows:", df.duplicated().sum())print("\nTarget distribution:")print(df["price"].describe())
```

For this experiment, we'll use a slightly different feature set from Project 1.

## **6. Step 3 — Feature selection**

```
features = [    "bedrooms",    "bathrooms",    "sqft_living",    "sqft_lot",    "floors",    "waterfront",    "view",    "condition",    "grade",    "sqft_above",    "sqft_basement",    "yr_built",    "yr_renovated"]X = df[features]y = df["price"]print("Features:", X.shape)print("Target:", y.shape)
```

We'll start with the same feature set as Project 1 so that our comparison is easier.

**Important observation:** Some features may be correlated.

For example:

- `sqft_living` and `sqft_above`.
- `sqft_living` and `sqft_basement`.
- `sqft_above` and `sqft_basement`.

This is called **multicollinearity**.

When features contain overlapping information, the regression coefficients may become unstable. Ridge Regression is particularly useful in such situations.

## **7. Step 4 — Exploratory Data Analysis**

Let's investigate feature correlations.

```
plt.figure(figsize=(13, 9))correlation = df[features + ["price"]].corr()sns.heatmap(    correlation,    annot=True,    cmap="coolwarm",    fmt=".2f")plt.title("Feature Correlation Heatmap")plt.show()
```

Pay attention to the relationships between input features.

Now inspect the target distribution:

```
plt.figure(figsize=(9, 5))sns.histplot(    df["price"],    bins=50,    kde=True)plt.title("House Price Distribution")plt.xlabel("Price")plt.show()
```

Questions:

1. Which features have strong correlations with price?
2. Which features are strongly correlated with each other?
3. Are there extreme house prices?

## **8. Step 5 — Train/test split**

```
X_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.20,    random_state=42)print("Training samples:", X_train.shape[0])print("Testing samples:", X_test.shape[0])
```

We must split before learning scaling parameters or training the models.

## **9. Step 6 — Why feature scaling matters**

Imagine we have two features:

| Feature     | Typical value |
| ----------- | ------------- |
| Bedrooms    | 3             |
| Living area | 2,000         |

These features operate on very different scales.

Ridge penalizes squared coefficient magnitudes. If features have very different scales, the penalty can affect their coefficients unevenly.

We use StandardScaler:

\\[ z=\frac{x-\mu}{\sigma} \\]

Where:

- \\(x\\): original feature.
- \\(\mu\\): training-set mean.
- \\(\sigma\\): training-set standard deviation.
- \\(z\\): standardized feature.

After scaling, features have approximately zero mean and unit variance.

We'll put scaling inside the pipeline so it learns its statistics from training data only.

## **10. Step 7 — Build Linear Regression baseline**

First, create a standard Linear Regression model with the same preprocessing.

```
linear_model = Pipeline([    ("imputer", SimpleImputer(strategy="median")),    ("scaler", StandardScaler()),    ("regressor", LinearRegression())])linear_model.fit(X_train, y_train)linear_train_pred = linear_model.predict(X_train)linear_test_pred = linear_model.predict(X_test)print("Linear Regression trained!")
```

We scale this model too so that coefficient comparisons with Ridge are more meaningful.

## **11. Step 8 — Build Ridge Regression**

Let's create our first Ridge model.

```
ridge_model = Pipeline([    ("imputer", SimpleImputer(strategy="median")),    ("scaler", StandardScaler()),    ("regressor", Ridge(alpha=1.0))])ridge_model.fit(X_train, y_train)ridge_train_pred = ridge_model.predict(X_train)ridge_test_pred = ridge_model.predict(X_test)print("Ridge Regression trained!")
```

The important difference is:

```
Ridge(alpha=1.0)
```

Instead of ordinary least squares, we're now applying L2 regularization.

## **12. Step 9 — Evaluate both models**

Let's create a reusable evaluation function.

```
def evaluate_model(name, y_train, train_pred, y_test, test_pred):    print(f"\n{name}")    print("-" * 40)    print(        "Training MAE:",        round(mean_absolute_error(y_train, train_pred), 2)    )    print(        "Testing MAE:",        round(mean_absolute_error(y_test, test_pred), 2)    )    print(        "Training RMSE:",        round(np.sqrt(mean_squared_error(y_train, train_pred)), 2)    )    print(        "Testing RMSE:",        round(np.sqrt(mean_squared_error(y_test, test_pred)), 2)    )    print(        "Training R2:",        round(r2_score(y_train, train_pred), 4)    )    print(        "Testing R2:",        round(r2_score(y_test, test_pred), 4)    )
```

Evaluate:

```
evaluate_model(    "Linear Regression",    y_train,    linear_train_pred,    y_test,    linear_test_pred)evaluate_model(    "Ridge Regression",    y_train,    ridge_train_pred,    y_test,    ridge_test_pred)
```

### **What should you look for?**

- Training error: how well the model fits training data.
- Testing error: how well it generalizes to unseen data.
- A large gap between training and testing performance can indicate overfitting.
- Ridge may improve test performance, but it isn't guaranteed to do so.

Remember: Ridge Regression is not automatically better than Linear Regression.

## **13. Step 10 — Experiment with alpha values**

Now let's investigate the most important hyperparameter in Ridge Regression.

We'll try multiple alpha values.

```
alphas = [    0.001,    0.01,    0.1,    1,    10,    100,    1000]results = []for alpha in alphas:    model = Pipeline([        ("imputer", SimpleImputer(strategy="median")),        ("scaler", StandardScaler()),        ("regressor", Ridge(alpha=alpha))    ])    model.fit(X_train, y_train)    train_pred = model.predict(X_train)    test_pred = model.predict(X_test)    results.append({        "Alpha": alpha,        "Train MAE": mean_absolute_error(y_train, train_pred),        "Test MAE": mean_absolute_error(y_test, test_pred),        "Train R2": r2_score(y_train, train_pred),        "Test R2": r2_score(y_test, test_pred)    })results_df = pd.DataFrame(results)print(results_df)
```

Visualize the results:

```
plt.figure(figsize=(9, 5))plt.plot(    results_df["Alpha"],    results_df["Test MAE"],    marker="o",    label="Test MAE")plt.xscale("log")plt.xlabel("Alpha (log scale)")plt.ylabel("Mean Absolute Error")plt.title("Effect of Alpha on Ridge Regression")plt.legend()plt.show()
```

Try to understand:

- Does increasing alpha always improve performance?
- At what point does regularization become too strong?
- What happens to training performance as alpha increases?

## **14. Step 11 — Visualize coefficient shrinkage**

This experiment will help you understand what Ridge actually does to coefficients.

```
coefficient_results = []for alpha in alphas:    model = Pipeline([        ("imputer", SimpleImputer(strategy="median")),        ("scaler", StandardScaler()),        ("regressor", Ridge(alpha=alpha))    ])    model.fit(X_train, y_train)    coefficients = model.named_steps["regressor"].coef_    for feature, coefficient in zip(features, coefficients):        coefficient_results.append({            "Alpha": alpha,            "Feature": feature,            "Coefficient": coefficient        })coefficient_df = pd.DataFrame(coefficient_results)
```

Plot:

```
plt.figure(figsize=(13, 7))sns.lineplot(    data=coefficient_df,    x="Alpha",    y="Coefficient",    hue="Feature",    marker="o")plt.xscale("log")plt.axhline(0, color="black", linestyle="--")plt.title("Ridge Regression: Coefficient Shrinkage")plt.show()
```

Notice how increasing alpha generally pulls coefficients closer to zero.

This is the central mechanism of Ridge Regression.

## **15. Step 12 — Tune alpha using cross-validation**

So far, we have used one train/test split.

But choosing alpha based only on that one test set would make our evaluation less reliable.

Instead, we'll use cross-validation on the training data.

```
from sklearn.linear_model import RidgeCVridge_cv_model = Pipeline([    ("imputer", SimpleImputer(strategy="median")),    ("scaler", StandardScaler()),    (        "regressor",        RidgeCV(            alphas=np.logspace(-3, 3, 30),            cv=5,            scoring="neg_mean_absolute_error"        )    )])ridge_cv_model.fit(X_train, y_train)best_alpha = ridge_cv_model.named_steps["regressor"].alpha_print("Best Alpha:", best_alpha)
```

Evaluate the tuned model:

```
tuned_pred = ridge_cv_model.predict(X_test)print(    "Tuned Ridge MAE:",    mean_absolute_error(y_test, tuned_pred))print(    "Tuned Ridge RMSE:",    np.sqrt(mean_squared_error(y_test, tuned_pred)))print(    "Tuned Ridge R2:",    r2_score(y_test, tuned_pred))
```

Cross-validation helps us choose hyperparameters without repeatedly using the test set for tuning.