# **Project 5 — Lasso Regression: Salary Prediction and Feature Selection**

In Project 4, we learned Ridge Regression (L2 regularization), which reduces the magnitude of model coefficients.

Now we'll learn **Lasso Regression (L1 regularization)**.

The interesting difference is that Lasso can reduce some feature coefficients to exactly zero. This means it can perform automatic feature selection while training the model.

We'll build a salary prediction model and investigate which features actually contribute to salary predictions.

[Las empresas en El Salvador adoptan inteligencia artificial en procesos de contratación y gestión - Infobae](https://images.openai.com/static-rsc-4/Ictg5qZFQd9kf6NkLIttLNTzqwUg3YGn2aBsPePbWFHLNEX2QKsk1hzwBxWV_FDt2B2WYIvSJ8Fq7Iil0_Gh6lgZw7TZHpwPhKqUWmoT9KJADlj09cInzztd5H0Il-MMHVcElJ8T-W3UuZ1uSldAUvq6CKxXjjquHeGsxhRHXp0?purpose=inline)

[infobae.com](https://www.infobae.com/el-salvador/2026/02/20/las-empresas-en-el-salvador-adoptan-inteligencia-artificial-en-procesos-de-contratacion-y-gestion/?utm_source=chatgpt.com)

Regression

Intermediate

L1 Regularization

Feature Selection

## **1. Project objective**

Imagine you're building a salary prediction system for an HR or recruitment platform.

You have information about employees and candidates, such as:

- Years of experience.
- Education level.
- Technical skills.
- Interview performance.
- Job level.
- Age.
- Certifications.

Your objective is to predict the expected annual salary.

But there's another challenge: not every feature is necessarily useful.

For example:

- Experience might strongly influence salary.
- Education might have some influence.
- A randomly generated employee ID should have no predictive value.
- An irrelevant feature may add noise to the model.

We'll use Lasso Regression to investigate this.

### **What you'll learn**

1. L1 regularization.
2. Difference between Ridge and Lasso.
3. Automatic feature selection.
4. Understanding coefficients.
5. Hyperparameter tuning using cross-validation.
6. How regularization affects model performance.

## **2. Understand Lasso Regression**

Recall the ordinary Linear Regression equation:

\\[ \hat{y}=b_0+b_1x_1+b_2x_2+\cdots+b_nx_n \\]

Lasso adds a penalty to the regression objective:

\\[ J(\beta)= \frac{1}{2n}\sum\_{i=1}^{n}(y_i-\hat y_i)^2 + \alpha\sum\_{j=1}^{p}|\beta_j| \\]

Where:

- First term: prediction error.
- Second term: sum of absolute coefficient values.
- \\(\alpha\\): regularization strength.
- \\(\beta_j\\): individual feature coefficients.

The key property is that Lasso can force some coefficients to exactly zero.

[Unlocking Regularization: Why Lasso Shrinks Some Parameters to Zero (and Ridge Doesn't!)](https://images.openai.com/static-rsc-4/U2W41RVMFp5R-dkdjGkXl-tA3nxVyvz7Bq_3a0Fp73oPbKj4St0hU69O5WBbus2Flp5KLtF5cIGyMLLF-iW3nHT4oXkineDRM8QCOvB1y2SkQiQ61HOYyHANQOwj90OBGMXAlNgwencbcZLO0bIX9t1Gl1OuG5XxoF1BbSs4D5I?purpose=inline)

[linkedin.com](https://www.linkedin.com/pulse/unlocking-regularization-why-lasso-shrinks-some-parameters-wajid-fgfcf?utm_source=chatgpt.com)

### **Ridge vs Lasso**

| Property                   | Ridge                    | Lasso                           |
| -------------------------- | ------------------------ | ------------------------------- |
| Regularization             | L2                       | L1                              |
| Penalty                    | Squared coefficients     | Absolute coefficients           |
| Shrinks coefficients       | Yes                      | Yes                             |
| Can make coefficients zero | Generally no             | Yes                             |
| Feature selection          | Not directly             | Yes                             |
| Useful when                | Many features contribute | Some features may be irrelevant |

**Remember:** Lasso doesn't automatically identify causal or genuinely important business factors. It identifies features that the fitted model uses under its particular data, preprocessing and regularization settings.

## **3. Dataset — Generate a synthetic salary dataset**

For this project, we'll generate a dataset ourselves.

Why synthetic?

We know how the salary values are generated. This allows us to test whether Lasso can identify useful features and eliminate irrelevant ones.

We'll generate 1,000 employee records.

Our features will include:

| Feature         | Type        | Expected usefulness   |
| --------------- | ----------- | --------------------- |
| Experience      | Numerical   | High                  |
| Education       | Categorical | High                  |
| Skill score     | Numerical   | High                  |
| Interview score | Numerical   | Moderate              |
| Certifications  | Numerical   | Moderate              |
| Age             | Numerical   | Potentially redundant |
| Employee ID     | Numerical   | Irrelevant            |
| Random score    | Numerical   | Irrelevant            |
| Job level       | Categorical | High                  |

The dataset is simulated for learning, not representative of actual salary distributions or hiring practices.

## **4. Step 1 — Import libraries**

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_split, GridSearchCVfrom sklearn.linear_model import LinearRegression, Ridge, Lassofrom sklearn.preprocessing import StandardScaler, OneHotEncoderfrom sklearn.compose import ColumnTransformerfrom sklearn.pipeline import Pipelinefrom sklearn.impute import SimpleImputerfrom sklearn.metrics import (    mean_absolute_error,    mean_squared_error,    r2_score)
```

New libraries and concepts:

- `Lasso`: implements L1 regularization.
- `GridSearchCV`: tests hyperparameter values using cross-validation.
- `OneHotEncoder`: converts categorical features into numerical columns.
- `ColumnTransformer`: applies different preprocessing to different feature types.

## **5. Step 2 — Generate the dataset**

```
job_level = np.random.choice(    ["Junior", "Mid", "Senior"],    n,    p=[0.4, 0.4, 0.2])employee_id = np.arange(1001, 1001 + n)random_score = np.random.normal(50, 15, n)# Create salary using selected featureseducation_bonus = pd.Series(education).map({    "Bachelor": 0,    "Master": 10000,    "PhD": 20000}).to_numpy()job_bonus = pd.Series(job_level).map({    "Junior": 0,    "Mid": 12000,    "Senior": 25000}).to_numpy()salary = (    25000    + experience * 2200    + skill_score * 300    + interview_score * 100    + certifications * 1500    + education_bonus    + job_bonus    + np.random.normal(0, 5000, n))df = pd.DataFrame({    "experience": experience,    "age": age,    "education": education,    "skill_score": skill_score,    "interview_score": interview_score,    "certifications": certifications,    "job_level": job_level,    "employee_id": employee_id,    "random_score": random_score,    "salary": salary})print(df.head())print("Dataset shape:", df.shape)
```

**Understand the salary formula:**

For example:

\\[ Salary = 25000 + 2200(Experience) + 300(SkillScore) + \dots \\]

We also add random noise to make the prediction problem less perfectly deterministic.

Notice that `employee_id` and `random_score` do not appear in the salary formula. They are deliberately included as irrelevant features.

This gives us an opportunity to test feature selection.

## **6. Step 3 — Explore the dataset**

```
print(df.info())print("\nMissing values:")print(df.isnull().sum())print("\nDuplicate rows:")print(df.duplicated().sum())print("\nSalary statistics:")print(df["salary"].describe())
```

Visualize salary distribution:

```
plt.figure(figsize=(9, 5))sns.histplot(    df["salary"],    bins=40,    kde=True)plt.title("Employee Salary Distribution")plt.xlabel("Annual Salary")plt.ylabel("Number of Employees")plt.show()
```

Experience vs salary:

```
plt.figure(figsize=(8, 5))sns.scatterplot(    data=df,    x="experience",    y="salary",    alpha=0.6)plt.title("Experience vs Salary")plt.xlabel("Years of Experience")plt.ylabel("Annual Salary")plt.show()
```

Skill score vs salary:

```
plt.figure(figsize=(8, 5))sns.scatterplot(    data=df,    x="skill_score",    y="salary",    alpha=0.6)plt.title("Skill Score vs Salary")plt.show()
```

Questions:

1. Does experience appear to have a relationship with salary?
2. Does skill score appear to influence salary?
3. Is the salary distribution approximately normal?
4. Can you identify the irrelevant features from the dataset design?

## **7. Step 4 — Separate features and target**

Our target is `salary`.

```
X = df.drop(columns=["salary"])y = df["salary"]print("Feature shape:", X.shape)print("Target shape:", y.shape)
```

Identify numerical and categorical features:

```
numerical_features = X.select_dtypes(    include=["int64", "float64"]).columns.tolist()categorical_features = X.select_dtypes(    include=["object"]).columns.tolist()print("Numerical features:", numerical_features)print("Categorical features:", categorical_features)
```

## **8. Step 5 — Split training and testing data**

```
X_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.20,    random_state=42)print("Training samples:", X_train.shape[0])print("Testing samples:", X_test.shape[0])
```

We'll use 80% for training and 20% for testing.

## **9. Step 6 — Preprocessing**

We have numerical and categorical features, so we'll create separate preprocessing pipelines.

**Numerical preprocessing:**

```
numerical_transformer = Pipeline([    ("imputer", SimpleImputer(strategy="median")),    ("scaler", StandardScaler())])
```

StandardScaler is important because Lasso penalizes coefficient magnitudes.

Without scaling, features with different numerical ranges may be penalized unevenly.

**Categorical preprocessing:**

```
categorical_transformer = Pipeline([    ("imputer", SimpleImputer(strategy="most_frequent")),    (        "encoder",        OneHotEncoder(handle_unknown="ignore")    )])
```

For example:

```
education
Bachelor
Master
PhD
```

One-hot encoding converts these into separate binary columns:

```
education_Bachelor
education_Master
education_PhD
```

**Combine preprocessing:**

```
preprocessor = ColumnTransformer([    ("num", numerical_transformer, numerical_features),    ("cat", categorical_transformer, categorical_features)])
```

## **10. Step 7 — Build a Linear Regression baseline**

Before applying Lasso, let's establish a baseline.

```
linear_model = Pipeline([    ("preprocessor", preprocessor),    ("regressor", LinearRegression())])linear_model.fit(X_train, y_train)linear_train_pred = linear_model.predict(X_train)linear_test_pred = linear_model.predict(X_test)
```

This model gives us a reference point for comparing Lasso.

## **11. Step 8 — Build the Lasso Regression model**

Now create the Lasso model.

```
lasso_model = Pipeline([    ("preprocessor", preprocessor),    (        "regressor",        Lasso(            alpha=100,            max_iter=100000        )    )])lasso_model.fit(X_train, y_train)lasso_train_pred = lasso_model.predict(X_train)lasso_test_pred = lasso_model.predict(X_test)print("Lasso training completed!")
```

Why `alpha=100`?

It's just an initial experimental value. We don't know whether it is optimal.

We'll investigate different alpha values later.

Also, the numerical value of alpha depends on the scale and magnitude of the target and transformed features. Don't directly compare alpha values across unrelated datasets or implementations.

## **12. Step 9 — Evaluate both models**

Let's create a reusable evaluation function.

```
def evaluate_model(name, actual_train, train_pred,                   actual_test, test_pred):    print(f"\n{name}")    print("-" * 40)    print(        "Train MAE:",        round(mean_absolute_error(actual_train, train_pred), 2)    )    print(        "Test MAE:",        round(mean_absolute_error(actual_test, test_pred), 2)    )    print(        "Train RMSE:",        round(np.sqrt(mean_squared_error(actual_train, train_pred)), 2)    )    print(        "Test RMSE:",        round(np.sqrt(mean_squared_error(actual_test, test_pred)), 2)    )    print(        "Train R2:",        round(r2_score(actual_train, train_pred), 4)    )    print(        "Test R2:",        round(r2_score(actual_test, test_pred), 4)    )
```

Compare:

```
evaluate_model(    "Linear Regression",    y_train,    linear_train_pred,    y_test,    linear_test_pred)evaluate_model(    "Lasso Regression",    y_train,    lasso_train_pred,    y_test,    lasso_test_pred)
```

Observe:

- Which model has lower test MAE?
- Which model has higher test R²?
- How different are training and testing scores?

Don't assume Lasso must outperform Linear Regression. In this particular synthetic dataset, many features genuinely contribute to salary, and ordinary Linear Regression may already perform well.

## **13. Step 10 — Experiment with alpha**

Now let's understand how regularization strength affects the model.

We'll test several alpha values.

```
alphas = [    0.001,    0.01,    0.1,    1,    10,    100,    500,    1000,    5000]results = []for alpha in alphas:    model = Pipeline([        ("preprocessor", preprocessor),        (            "regressor",            Lasso(                alpha=alpha,                max_iter=100000            )        )    ])    model.fit(X_train, y_train)    train_pred = model.predict(X_train)    test_pred = model.predict(X_test)    results.append({        "Alpha": alpha,        "Train MAE": mean_absolute_error(y_train, train_pred),        "Test MAE": mean_absolute_error(y_test, test_pred),        "Train R2": r2_score(y_train, train_pred),        "Test R2": r2_score(y_test, test_pred)    })results_df = pd.DataFrame(results)print(results_df)
```

Visualize the results:

```
plt.figure(figsize=(9, 5))plt.plot(    results_df["Alpha"],    results_df["Test MAE"],    marker="o")plt.xscale("log")plt.xlabel("Alpha (log scale)")plt.ylabel("Test MAE")plt.title("Effect of Alpha on Lasso Regression")plt.show()
```

**What should you observe?**

As alpha increases:

- Coefficients generally become smaller.
- Some coefficients may become exactly zero.
- The model may become simpler.
- If alpha becomes too large, important features may also be removed, causing underfitting.

## **14. Step 11 — Feature selection using Lasso**

This is the most important part of the project.

Let's inspect the coefficients learned by Lasso.

First, retrieve the transformed feature names:

```
fitted_preprocessor = lasso_model.named_steps["preprocessor"]feature_names = fitted_preprocessor.get_feature_names_out()coefficients = lasso_model.named_steps["regressor"].coef_coefficient_df = pd.DataFrame({    "Feature": feature_names,    "Coefficient": coefficients})coefficient_df["Absolute Coefficient"] = (    coefficient_df["Coefficient"].abs())print(    coefficient_df.sort_values(        by="Absolute Coefficient",        ascending=False    ))
```

Now identify selected and removed features:

```
selected_features = coefficient_df[    coefficient_df["Coefficient"] != 0]removed_features = coefficient_df[    coefficient_df["Coefficient"] == 0]print("Selected Features:")print(selected_features["Feature"].tolist())print("\nFeatures with zero coefficients:")print(removed_features["Feature"].tolist())
```



Key concept

&#x20;If Lasso sets the coefficient of a feature to exactly zero, that feature does not contribute to predictions in that fitted linear model.



In our generated dataset, `employee_id` and `random_score` are designed to be irrelevant. Investigate whether Lasso removes them.

It may not remove every irrelevant feature at every alpha value. Feature selection depends on noise, correlations, sample size and regularization strength.

Visualize the coefficients:

```
plt.figure(figsize=(12, 6))sns.barplot(    data=coefficient_df.sort_values(        "Coefficient",        ascending=False    ),    x="Coefficient",    y="Feature")plt.title("Lasso Regression Feature Coefficients")plt.axvline(0, color="black", linestyle="--")plt.show()
```

## **15. Step 12 — Find the best alpha using cross-validation**

Manually selecting alpha is not ideal.

We'll use `GridSearchCV` to find a suitable value through five-fold cross-validation.

```
lasso_pipeline = Pipeline([    ("preprocessor", preprocessor),    (        "regressor",        Lasso(max_iter=100000)    )])param_grid = {    "regressor__alpha": np.logspace(-2, 4, 30)}grid_search = GridSearchCV(    estimator=lasso_pipeline,    param_grid=param_grid,    cv=5,    scoring="neg_mean_absolute_error",    n_jobs=-1)grid_search.fit(X_train, y_train)print("Best Alpha:", grid_search.best_params_)print("Best CV MAE:", -grid_search.best_score_)
```

Evaluate the best model:

```
best_lasso = grid_search.best_estimator_best_predictions = best_lasso.predict(X_test)print(    "Test MAE:",    mean_absolute_error(y_test, best_predictions))print(    "Test RMSE:",    np.sqrt(mean_squared_error(y_test, best_predictions)))print(    "Test R2:",    r2_score(y_test, best_predictions))
```

Why do we use cross-validation?

Instead of evaluating one alpha on one particular training split, we test it across multiple training/validation folds.

The test set remains untouched until final evaluation.

## **16. Step 13 — Compare Ridge, Lasso and Linear Regression**

Now let's compare the three approaches from Projects 1, 4 and 5.

```
models = {    "Linear Regression": LinearRegression(),    "Ridge Regression": Ridge(alpha=100),    "Lasso Regression": Lasso(        alpha=100,        max_iter=100000    )}comparison = []for name, estimator in models.items():    model = Pipeline([        ("preprocessor", preprocessor),        ("regressor", estimator)    ])    model.fit(X_train, y_train)    predictions = model.predict(X_test)    comparison.append({        "Model": name,        "MAE": mean_absolute_error(y_test, predictions),        "RMSE": np.sqrt(            mean_squared_error(y_test, predictions)        ),        "R2": r2_score(y_test, predictions)    })comparison_df = pd.DataFrame(comparison)print(comparison_df)
```

This is a useful model comparison exercise, but note that Ridge and Lasso are using the same arbitrary alpha here. For a fairer comparison, tune their hyperparameters independently using cross-validation.

## **17. Practical challenges**

After completing the implementation, try these experiments.

**Challenge 1 — Change regularization strength**

Test alpha values from 0.001 to 10,000. Observe how many coefficients become zero.

**Challenge 2 — Remove irrelevant features**

Remove `employee_id` and `random_score` manually. Compare model performance before and after.

**Challenge 3 — Introduce correlated features**

Add a feature strongly correlated with experience. Observe how Lasso distributes coefficients between correlated variables.

**Challenge 4 — Compare Ridge vs Lasso**

Train both models with independently tuned hyperparameters. Compare their prediction performance and coefficients.

**Challenge 5 — Investigate feature selection**

Increase alpha gradually and record the number of nonzero coefficients.

## **18. Project completion checklist**

**Project 5 progress**

# **0%**

Generate the synthetic salary dataset

Explore the dataset and salary distribution

Understand L1 regularization mathematically

Separate features and target

Perform numerical and categorical preprocessing

Train Linear Regression baseline

Train Lasso Regression

Evaluate training and testing performance

Experiment with different alpha values

Inspect Lasso coefficients

Identify zero-coefficient features

Tune alpha using cross-validation

Compare Linear, Ridge and Lasso

Document observations and conclusions

0 of 14 completed. This tracker is local to this conversation.

## **What you should understand before moving forward**

Let's connect the last three projects:

| Project   | Algorithm             | Main concept                            |
| --------- | --------------------- | --------------------------------------- |
| Project 3 | Polynomial Regression | Nonlinear relationships                 |
| Project 4 | Ridge Regression      | L2 regularization                       |
| Project 5 | Lasso Regression      | L1 regularization and feature selection |

The biggest takeaway from this project:

**Linear Regression tries to fit the data. Ridge controls coefficient magnitude. Lasso controls coefficient magnitude and can eliminate features entirely.**

Once you complete this project, we'll move to **Project 6 — Elastic Net Regression: Combining L1 and L2 Regularization**, where you'll learn how to combine the strengths of Ridge and Lasso.