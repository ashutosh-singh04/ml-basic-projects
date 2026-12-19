# **Project 6 — Elastic Net Regression: Used Car Price Prediction**

In our previous two projects, we explored:

- **Ridge Regression:** L2 regularization, which shrinks coefficients.
- **Lasso Regression:** L1 regularization, which can eliminate features by setting coefficients to zero.

Now we'll combine both approaches using **Elastic Net Regression**.

We'll build a used car price prediction model and investigate how combining L1 and L2 regularization affects model performance and feature selection.

Regression

Intermediate

Elastic Net

Regularization

## **1. Project objective**

Imagine you're developing a platform where users can buy and sell used cars.

A seller enters information about a vehicle:

- Manufacturing year.
- Kilometers driven.
- Fuel type.
- Transmission.
- Engine capacity.
- Mileage.
- Number of previous owners.
- Brand and model.

Your model estimates the expected selling price.

But there's a challenge: several car features are related to one another.

For example:

- Manufacturing year and kilometers driven may be related.
- Engine capacity and horsepower may be related.
- Brand and model may contain overlapping information.

We want a model that can manage these relationships while controlling unnecessary complexity.

### **Learning outcomes**

1. Understand Elastic Net mathematically.
2. Understand the relationship between L1 and L2 regularization.
3. Learn `l1_ratio` and `alpha`.
4. Perform numerical and categorical preprocessing.
5. Compare Linear, Ridge, Lasso and Elastic Net.
6. Tune hyperparameters using cross-validation.
7. Investigate feature selection and coefficient shrinkage.

## **2. Understand Elastic Net**

Let's recall the regularization objectives.

**Ridge Regression (L2):**

\\[ J(\beta)=MSE+\alpha\sum\_{j=1}^{p}\beta_j^2 \\]

**Lasso Regression (L1):**

\\[ J(\beta)=MSE+\alpha\sum\_{j=1}^{p}|\beta_j| \\]

**Elastic Net:**

\\[ J(\beta)=MSE+\alpha\left[ r\sum\_{j=1}^{p}|\beta_j| + \frac{1-r}{2}\sum\_{j=1}^{p}\beta_j^2 \right] \\]

Where:

- \\(\alpha\\) controls overall regularization strength.
- \\(r\\) is the `l1_ratio`.
- L1 encourages sparse coefficients.
- L2 encourages coefficient shrinkage.

In Scikit-learn, `l1_ratio` controls the balance.

| l1_ratio | Behavior                     |
| -------- | ---------------------------- |
| 0        | Ridge-like L2 regularization |
| 0.25     | Mostly L2, some L1           |
| 0.5      | Equal L1/L2 mixing           |
| 0.75     | Mostly L1, some L2           |
| 1        | Lasso-like L1 regularization |


**Important:** Elastic Net is particularly useful when you have many features, including groups of correlated features. Lasso may arbitrarily select one feature from a correlated group, whereas Elastic Net can encourage related features to remain together.

## **3. Dataset**

For this project, we'll generate a synthetic used-car dataset.

Why synthetic?

We know how the selling prices are generated. This allows us to investigate whether Elastic Net can identify meaningful features and control irrelevant ones.

We'll create 2,000 car records.

| Feature            | Type        |
| ------------------ | ----------- |
| Brand              | Categorical |
| Fuel type          | Categorical |
| Transmission       | Categorical |
| Manufacturing year | Numerical   |
| Kilometers driven  | Numerical   |
| Engine capacity    | Numerical   |
| Mileage            | Numerical   |
| Horsepower         | Numerical   |
| Number of owners   | Numerical   |
| Car age            | Numerical   |
| Random feature     | Numerical   |
| Selling price      | Target      |

Some features will deliberately contain overlapping information.

## **4. Step 1 — Import libraries**

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_split, GridSearchCVfrom sklearn.linear_model import (    LinearRegression,    Ridge,    Lasso,    ElasticNet)from sklearn.preprocessing import StandardScaler, OneHotEncoderfrom sklearn.compose import ColumnTransformerfrom sklearn.pipeline import Pipelinefrom sklearn.impute import SimpleImputerfrom sklearn.metrics import (    mean_absolute_error,    mean_squared_error,    r2_score)
```

New algorithm:

```
from sklearn.linear_model import ElasticNet
```

This is the Scikit-learn implementation of Elastic Net.

## **5. Step 2 — Generate the dataset**

```
fuel_bonus = pd.Series(fuel_type).map({    "Petrol": 0,    "Diesel": 40000,    "CNG": -10000}).to_numpy()transmission_bonus = pd.Series(transmission).map({    "Manual": 0,    "Automatic": 60000}).to_numpy()# Generate selling priceprice = (    500000    - car_age * 25000    - km_driven * 1.5    + engine * 150    + horsepower * 500    + mileage * 3000    - owners * 25000    + brand_bonus    + fuel_bonus    + transmission_bonus    + np.random.normal(0, 40000, n))df = pd.DataFrame({    "brand": brand,    "fuel_type": fuel_type,    "transmission": transmission,    "year": year,    "car_age": car_age,    "km_driven": km_driven,    "engine": engine,    "horsepower": horsepower,    "mileage": mileage,    "owners": owners,    "random_feature": random_feature,    "price": price})print(df.head())print("Dataset shape:", df.shape)
```

### **Understand the generated data**

Notice these relationships:

- `year` and `car_age` are strongly related.
- `engine` and `horsepower` are correlated.
- `random_feature` does not contribute to the price formula.
- `brand`, `fuel_type` and `transmission` affect the generated price.

This dataset gives us a useful environment for investigating correlated features.

**Note:** This is simulated data, not actual market pricing. Some generated prices may be unrealistic. Our goal is understanding the algorithm, not building a production valuation system.

## **6. Step 3 — Explore the dataset**

```
print(df.info())print("\nMissing values:")print(df.isnull().sum())print("\nDuplicates:")print(df.duplicated().sum())print("\nPrice statistics:")print(df["price"].describe())
```

Visualize price distribution:

```
plt.figure(figsize=(9, 5))sns.histplot(    df["price"],    bins=40,    kde=True)plt.title("Used Car Price Distribution")plt.xlabel("Selling Price")plt.show()
```

Kilometers driven vs price:

```
plt.figure(figsize=(8, 5))sns.scatterplot(    data=df,    x="km_driven",    y="price",    alpha=0.5)plt.title("Kilometers Driven vs Car Price")plt.show()
```

Car age vs price:

```
plt.figure(figsize=(8, 5))sns.scatterplot(    data=df,    x="car_age",    y="price",    alpha=0.5)plt.title("Car Age vs Selling Price")plt.show()
```

### **Correlation analysis**

```
plt.figure(figsize=(10, 7))correlation = df.select_dtypes(    include=np.number).corr()sns.heatmap(    correlation,    annot=True,    cmap="coolwarm",    fmt=".2f")plt.title("Numerical Feature Correlation")plt.show()
```

Pay particular attention to:

- `year` vs `car_age`.
- `engine` vs `horsepower`.
- `km_driven` vs `price`.

## **7. Step 4 — Separate features and target**

```
X = df.drop(columns=["price"])y = df["price"]numerical_features = X.select_dtypes(    include=np.number).columns.tolist()categorical_features = X.select_dtypes(    include="object").columns.tolist()print("Numerical features:", numerical_features)print("Categorical features:", categorical_features)
```

## **8. Step 5 — Split the dataset**

```
X_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.20,    random_state=42)print("Training samples:", X_train.shape[0])print("Testing samples:", X_test.shape[0])
```

## **9. Step 6 — Preprocessing**

Numerical features need imputation and scaling.

```
numerical_transformer = Pipeline([    ("imputer", SimpleImputer(strategy="median")),    ("scaler", StandardScaler())])
```

Categorical features need imputation and one-hot encoding.

```
categorical_transformer = Pipeline([    ("imputer", SimpleImputer(strategy="most_frequent")),    (        "encoder",        OneHotEncoder(handle_unknown="ignore")    )])
```

Combine the transformers:

```
preprocessor = ColumnTransformer([    ("num", numerical_transformer, numerical_features),    ("cat", categorical_transformer, categorical_features)])
```

**Why scale the features?**

Elastic Net applies penalties to coefficient magnitudes. Without scaling, differences in feature units can affect the regularization unevenly.

## **10. Step 7 — Build a Linear Regression baseline**

```
linear_model = Pipeline([    ("preprocessor", preprocessor),    ("regressor", LinearRegression())])linear_model.fit(X_train, y_train)linear_pred = linear_model.predict(X_test)print("Linear Regression trained!")
```

This is our reference model.

## **11. Step 8 — Train Elastic Net**

```
elastic_model = Pipeline([    ("preprocessor", preprocessor),    (        "regressor",        ElasticNet(            alpha=1.0,            l1_ratio=0.5,            max_iter=100000        )    )])elastic_model.fit(X_train, y_train)elastic_pred = elastic_model.predict(X_test)print("Elastic Net trained!")
```

Let's understand the two important parameters:

```
ElasticNet(    alpha=1.0,    l1_ratio=0.5)
```

- `alpha`: controls overall regularization strength.
- `l1_ratio`: controls the balance between L1 and L2 penalties.

We selected 0.5 as an initial experiment, not because it is necessarily optimal.

## **12. Step 9 — Model evaluation**

```
def evaluate_model(name, actual, predicted):    mae = mean_absolute_error(actual, predicted)    mse = mean_squared_error(actual, predicted)    rmse = np.sqrt(mse)    r2 = r2_score(actual, predicted)    print(f"\n{name}")    print("-" * 40)    print("MAE:", round(mae, 2))    print("RMSE:", round(rmse, 2))    print("R2:", round(r2, 4))evaluate_model(    "Linear Regression",    y_test,    linear_pred)evaluate_model(    "Elastic Net",    y_test,    elastic_pred)
```

Observe:

- Which model has lower MAE?
- Which model has lower RMSE?
- Does Elastic Net improve generalization?

Don't assume that regularization will always improve the prediction score.

## **13. Step 10 — Experiment with l1_ratio**

This is an important experiment.

We'll keep alpha fixed and change the L1/L2 balance.

```
l1_ratios = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]ratio_results = []for ratio in l1_ratios:    model = Pipeline([        ("preprocessor", preprocessor),        (            "regressor",            ElasticNet(                alpha=1.0,                l1_ratio=ratio,                max_iter=100000            )        )    ])    model.fit(X_train, y_train)    predictions = model.predict(X_test)    ratio_results.append({        "L1 Ratio": ratio,        "MAE": mean_absolute_error(y_test, predictions),        "RMSE": np.sqrt(            mean_squared_error(y_test, predictions)        ),        "R2": r2_score(y_test, predictions)    })ratio_df = pd.DataFrame(ratio_results)print(ratio_df)
```

### **What should you observe?**

- Low `l1_ratio`: stronger Ridge-like behavior.
- High `l1_ratio`: stronger Lasso-like behavior.
- `l1_ratio=1`: equivalent to Lasso's L1 penalty.

## **14. Step 11 — Experiment with alpha**

Now let's keep `l1_ratio` fixed and change alpha.

```
alphas = [    0.001,    0.01,    0.1,    1,    10,    100,    1000]alpha_results = []for alpha in alphas:    model = Pipeline([        ("preprocessor", preprocessor),        (            "regressor",            ElasticNet(                alpha=alpha,                l1_ratio=0.5,                max_iter=100000            )        )    ])    model.fit(X_train, y_train)    predictions = model.predict(X_test)    alpha_results.append({        "Alpha": alpha,        "MAE": mean_absolute_error(y_test, predictions),        "RMSE": np.sqrt(            mean_squared_error(y_test, predictions)        ),        "R2": r2_score(y_test, predictions)    })alpha_df = pd.DataFrame(alpha_results)print(alpha_df)
```

Plot:

```
plt.figure(figsize=(9, 5))plt.plot(    alpha_df["Alpha"],    alpha_df["MAE"],    marker="o")plt.xscale("log")plt.xlabel("Alpha")plt.ylabel("MAE")plt.title("Effect of Alpha on Elastic Net")plt.show()
```

Increasing alpha generally makes regularization stronger, but the best value depends on the dataset.

## **15. Step 12 — Inspect feature coefficients**

Now investigate which features have the largest coefficients and which have been reduced to zero.

```
fitted_preprocessor = elastic_model.named_steps["preprocessor"]feature_names = fitted_preprocessor.get_feature_names_out()coefficients = elastic_model.named_steps["regressor"].coef_coefficient_df = pd.DataFrame({    "Feature": feature_names,    "Coefficient": coefficients})coefficient_df["Absolute Coefficient"] = (    coefficient_df["Coefficient"].abs())print(    coefficient_df.sort_values(        "Absolute Coefficient",        ascending=False    ))
```

Find zero coefficients:

```
zero_features = coefficient_df[    coefficient_df["Coefficient"] == 0]selected_features = coefficient_df[    coefficient_df["Coefficient"] != 0]print("Selected features:")print(selected_features["Feature"].tolist())print("\nZero coefficient features:")print(zero_features["Feature"].tolist())
```

**Important:** These coefficients belong to the model with `alpha=1.0` and `l1_ratio=0.5`. They are not necessarily the coefficients of the best model.

Also, because numerical features were standardized, numerical coefficients represent the change in predicted price associated with a one-standard-deviation change in that feature, holding other transformed features constant. Categorical coefficients are interpreted relative to the encoding's reference category.

## **16. Step 13 — Tune Elastic Net using GridSearchCV**

Instead of manually choosing alpha and l1_ratio, we'll tune both using cross-validation.

```
elastic_pipeline = Pipeline([    ("preprocessor", preprocessor),    (        "regressor",        ElasticNet(max_iter=100000)    )])param_grid = {    "regressor__alpha": np.logspace(-3, 3, 15),    "regressor__l1_ratio": [        0.1,        0.25,        0.5,        0.75,        0.9    ]}grid_search = GridSearchCV(    estimator=elastic_pipeline,    param_grid=param_grid,    cv=5,    scoring="neg_mean_absolute_error",    n_jobs=-1)grid_search.fit(X_train, y_train)print("Best parameters:", grid_search.best_params_)print("Best CV MAE:", -grid_search.best_score_)
```

Evaluate the tuned model:

```
best_model = grid_search.best_estimator_best_predictions = best_model.predict(X_test)evaluate_model(    "Optimized Elastic Net",    y_test,    best_predictions)
```

Cross-validation selects the hyperparameters using training data. The test set is used only for the final evaluation.

## **17. Step 14 — Compare all four regression models**

Let's compare:

- Linear Regression.
- Ridge Regression.
- Lasso Regression.
- Elastic Net Regression.

```
models = {    "Linear": LinearRegression(),    "Ridge": Ridge(alpha=1.0),    "Lasso": Lasso(        alpha=1.0,        max_iter=100000    ),    "Elastic Net": ElasticNet(        alpha=1.0,        l1_ratio=0.5,        max_iter=100000    )}comparison = []for name, estimator in models.items():    model = Pipeline([        ("preprocessor", preprocessor),        ("regressor", estimator)    ])    model.fit(X_train, y_train)    predictions = model.predict(X_test)    comparison.append({        "Model": name,        "MAE": mean_absolute_error(y_test, predictions),        "RMSE": np.sqrt(            mean_squared_error(y_test, predictions)        ),        "R2": r2_score(y_test, predictions)    })comparison_df = pd.DataFrame(comparison)print(comparison_df.sort_values("MAE"))
```

This comparison uses the same arbitrary regularization strength for the three regularized models. For a more rigorous comparison, use independently tuned Ridge, Lasso and Elastic Net models.

## **18. Practical experiments**

**Experiment 1 — Remove correlated features**

Remove `car_age` while keeping `year`, then reverse the experiment. Compare the performance and coefficients.

**Experiment 2 — Add more correlated features**

Create a feature such as `engine_power = horsepower * 1.1 + noise`. Investigate how Ridge, Lasso and Elastic Net distribute coefficients.

**Experiment 3 — Change l1_ratio**

Compare 0.1, 0.5, 0.9 and 1.0. Count the number of zero coefficients.

**Experiment 4 — Compare model complexity**

Investigate how increasing alpha changes the number of nonzero coefficients.

**Experiment 5 — Build your own prediction**

Create a new car record and use the tuned model to predict its selling price.

```
new_car = pd.DataFrame([{    "brand": "Hyundai",    "fuel_type": "Petrol",    "transmission": "Manual",    "year": 2020,    "car_age": 5,    "km_driven": 40000,    "engine": 1200,    "horsepower": 84,    "mileage": 20,    "owners": 1,    "random_feature": 50}])predicted_price = best_model.predict(new_car)print("Predicted price:", predicted_price[0])
```

This example assumes the same feature schema and generation year used in our synthetic dataset.

## **19. Project completion checklist**

**Project 6 progress**

# **0%**

Generate the used-car dataset

Understand the data generation process

Perform exploratory data analysis

Investigate feature correlations

Separate numerical and categorical features

Build preprocessing pipeline

Train Linear Regression baseline

Train Elastic Net

Evaluate model performance

Experiment with l1_ratio

Experiment with alpha

Inspect feature coefficients

Tune hyperparameters using GridSearchCV

Compare Linear, Ridge, Lasso and Elastic Net

Generate a prediction for a new car

Document observations and conclusions

0 of 16 completed. This tracker is local to this conversation.

## **What you should understand after Project 6**

| Algorithm         | Regularization | Main purpose                            |
| ----------------- | -------------- | --------------------------------------- |
| Linear Regression | None           | Learn linear relationships              |
| Ridge             | L2             | Shrink coefficients                     |
| Lasso             | L1             | Shrink and eliminate coefficients       |
| Elastic Net       | L1 + L2        | Combine shrinkage and feature selection |

The most important lesson is that choosing an algorithm isn't just about finding the lowest error. You should also understand how the model handles features, correlations, complexity and generalization.

**Next project:** Project 7 — Decision Tree Regression: Electricity Consumption Prediction. We'll leave linear models and learn how a model can make predictions through a sequence of decision rules rather than a linear equation.