# Project 1: House Price Prediction using Linear Regression

(Beginner) (Supervised ML – Regression)

Our first project is to build a Machine Learning model that predicts house prices based on property characteristics.

We'll use **Python, Pandas, NumPy, Matplotlib and Scikit-learn**.

The most important thing: we'll not just train a model. We'll understand what happens at every step and why we do it.

## 1. Understand the problem

Imagine someone wants to sell a house and asks:

"What should be the expected selling price of my house?"

We can build a model that learns from historical house sales.

For example:

| Area (sq ft) | Bedrooms | Bathrooms | Price    |
| ------------ | -------- | --------- | -------- |
| 1,000        | 2        | 1         | ₹40 lakh |
| 1,500        | 3        | 2         | ₹60 lakh |
| 2,000        | 3        | 2         | ₹80 lakh |
| 2,500        | 4        | 3         | ₹1 crore |

These are illustrative values, not actual dataset records.

Our objective is to learn a relationship between house features and selling price.

**Problem type:** Supervised Learning → Regression

- Input (X): House characteristics.
- Output (y): House selling price.
- Algorithm: Linear Regression.

## 2. Dataset

We'll use the Kaggle House Sales Prediction dataset.

Download House Sales Prediction Dataset

The dataset contains historical house sales from King County, USA.

Some important columns:

| Feature     | Description                   |
| ----------- | ----------------------------- |
| bedrooms    | Number of bedrooms            |
| bathrooms   | Number of bathrooms           |
| sqft_living | Living area                   |
| sqft_lot    | Land area                     |
| floors      | Number of floors              |
| waterfront  | Waterfront property indicator |
| condition   | Property condition            |
| grade       | Construction and design grade |
| yr_built    | Construction year             |
| price       | Selling price (target)        |

Download `kc_house_data.csv` and place it in your project folder.

## 3. Project structure

```

house-price-prediction/
│
├── kc_house_data.csv
├── house_price_prediction.ipynb
└── README.md
```

Install the required libraries:

```

pip install pandas numpy matplotlib seaborn scikit-learn
```

# 4. Step-by-step implementation

We'll divide the notebook into small sections. Run each code block separately and observe the output.

## Step 1: Import libraries

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_splitfrom sklearn.linear_model import LinearRegressionfrom sklearn.impute import SimpleImputerfrom sklearn.pipeline import Pipelinefrom sklearn.metrics import (    mean_absolute_error,    mean_squared_error,    r2_score)print("Libraries imported successfully!")
```

**Why do we need these libraries?**

| Library      | Purpose                          |
| ------------ | -------------------------------- |
| NumPy        | Mathematical operations          |
| Pandas       | Dataset loading and manipulation |
| Matplotlib   | Visualization                    |
| Seaborn      | Statistical visualization        |
| Scikit-learn | ML model and evaluation          |

## Step 2: Load the dataset

```
# Load datasetdf = pd.read_csv("kc_house_data.csv")# Display first five rowsprint(df.head())
```

Explanation:

- `pd.read_csv()` loads the CSV file into a DataFrame.
- `df.head()` displays the first five records.

Now inspect the dataset.

```
# Dataset dimensionsprint("Dataset shape:", df.shape)# Column informationprint("\nDataset information:")df.info()# Statistical summaryprint("\nStatistical summary:")print(df.describe())
```

**Understand the output:**

- `shape`: Number of rows and columns.
- `info()`: Data types and non-null counts.
- `describe()`: Mean, standard deviation, minimum, maximum and quartiles.

Questions to think about:

1. How many houses are available?
2. Which columns are numerical?
3. Are there missing values?
4. What is the average house price?
5. Is there a big difference between minimum and maximum prices?

## Step 3: Data cleaning and preparation

Before training a model, we should understand the quality of our dataset.

```
# Check missing valuesprint(df.isnull().sum())# Check duplicate recordsprint("Duplicate rows:", df.duplicated().sum())# Check target distributionprint(df["price"].describe())
```

Now select the features for our first model.

```
# Input featuresfeatures = [    "bedrooms",    "bathrooms",    "sqft_living",    "sqft_lot",    "floors",    "waterfront",    "view",    "condition",    "grade",    "sqft_above",    "sqft_basement",    "yr_built",    "yr_renovated"]# Independent variablesX = df[features]# Dependent variabley = df["price"]print("Input shape:", X.shape)print("Target shape:", y.shape)
```

**Why are we excluding some columns?**

- `id`: Just a unique identifier; it doesn't represent house characteristics.
- `date`: We'll leave date-related analysis for later.
- `zipcode`: We'll avoid treating location codes as ordinary numerical quantities.
- `lat` and `long`: We'll explore location features in a later experiment.

We are deliberately keeping the first model simple.

## Step 4: Exploratory Data Analysis (EDA)

EDA helps us understand relationships between variables before training the model.

**A. Understand house price distribution**

```
plt.figure(figsize=(9, 5))sns.histplot(df["price"], bins=50, kde=True)plt.title("House Price Distribution")plt.xlabel("House Price")plt.ylabel("Frequency")plt.show()
```

Observe:

- Is the distribution symmetric?
- Are most houses concentrated in a particular price range?
- Are there unusually expensive houses?

**B. Area vs House Price**

```
plt.figure(figsize=(9, 5))sns.scatterplot(    data=df,    x="sqft_living",    y="price",    alpha=0.4)plt.title("Living Area vs House Price")plt.xlabel("Living Area (sq ft)")plt.ylabel("House Price")plt.show()
```

This graph is important.

Look for a relationship between living area and house price.

If prices generally increase as living area increases, this suggests a positive relationship.

**C. Correlation analysis**

```
plt.figure(figsize=(12, 8))correlation = df[features + ["price"]].corr()sns.heatmap(    correlation,    annot=True,    cmap="coolwarm",    fmt=".2f")plt.title("Feature Correlation Heatmap")plt.show()
```

What is correlation?

Correlation measures the strength and direction of a linear relationship between two variables.

- +1: Perfect positive correlation.
- 0: No linear correlation.
- -1: Perfect negative correlation.

Important: Correlation does not prove causation.

Also notice whether some input features are highly correlated with one another. This can affect how we interpret regression coefficients.

## Step 5: Split the dataset

This is one of the most important concepts in Machine Learning.

We divide the dataset into:

- Training data: Used to teach the model.
- Testing data: Used to evaluate the model on unseen examples.

```
X_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.20,    random_state=42)print("Training samples:", X_train.shape[0])print("Testing samples:", X_test.shape[0])
```

Why `test_size=0.20`?

We are allocating:

- 80% for training.
- 20% for testing.

Why `random_state=42`?

It makes the split reproducible. Running the code again will give the same split.

**Important:** We split before fitting preprocessing steps. This prevents information from the test set leaking into training.

## Step 6: Create the Linear Regression model

Now we reach the main part of our project.

First, understand the mathematical intuition.

Linear Regression tries to find a relationship between input features and a numerical target.

For a single feature:

\\[ y = mx + c \\]

Where:

- \\(y\\): Predicted house price.
- \\(x\\): House area.
- \\(m\\): Slope or coefficient.
- \\(c\\): Intercept.

For multiple features:

\\[ \hat y = b_0+b_1x_1+b_2x_2+\cdots+b_nx_n \\]

For our project:

\\[ \begin{aligned} \text{Price} =\ &b_0 + b_1(\text{bedrooms})\\\ &+b_2(\text{bathrooms})\\\ &+b_3(\text{sqft living})+\cdots \end{aligned} \\]

The model learns these coefficients from training data.

**How does it learn?**

It tries to minimize the Mean Squared Error (MSE):

\\[ MSE = \frac{1}{n}\sum\_{i=1}^{n}(y_i-\hat y_i)^2 \\]

In simple words:

1. Make predictions.
2. Calculate prediction errors.
3. Square those errors.
4. Find the average.
5. Find coefficients that minimize this average.

For ordinary Linear Regression, Scikit-learn uses a least-squares solver to estimate the coefficients. We can explore gradient descent separately later.

### Train the model

```
# Create a pipelinemodel = Pipeline([    ("imputer", SimpleImputer(strategy="median")),    ("regressor", LinearRegression())])# Train the modelmodel.fit(X_train, y_train)print("Model training completed!")
```

Why use a Pipeline?

It combines preprocessing and model training into one workflow.

- `SimpleImputer`: Fills missing numerical values using the median learned from training data.
- `LinearRegression`: Learns the relationship between features and price.

This also ensures that the imputation values are learned only from training data.

## Step 7: Make predictions

Now our model is trained.

Let's predict prices for the test dataset.

```
# Predict house pricesy_pred = model.predict(X_test)# Compare actual and predicted valuescomparison = pd.DataFrame({    "Actual Price": y_test.values,    "Predicted Price": y_pred})print(comparison.head(10))
```

Here:

- `y_test`: Actual house prices.
- `y_pred`: Prices predicted by our model.

Observe the differences.

The predictions won't be perfectly accurate. That's normal.

## Step 8: Evaluate the model

How do we know whether our model is good?

We use evaluation metrics.

```
mae = mean_absolute_error(y_test, y_pred)mse = mean_squared_error(y_test, y_pred)rmse = np.sqrt(mse)r2 = r2_score(y_test, y_pred)print("Model Evaluation")print("----------------------")print("MAE:", round(mae, 2))print("MSE:", round(mse, 2))print("RMSE:", round(rmse, 2))print("R2 Score:", round(r2, 4))
```

Understand each metric:

| Metric | Meaning                                            |
| ------ | -------------------------------------------------- |
| MAE    | Average absolute prediction error                  |
| MSE    | Average squared prediction error                   |
| RMSE   | Error expressed in the target's original units     |
| R²     | How much target variance is explained by the model |

For example, if MAE is 50,000, the model's average absolute prediction error is approximately $50,000.

Remember, this dataset uses US dollars.

**How to interpret R²:**

- R² = 1: Perfect fit.
- R² = 0: No improvement over predicting the test-set mean, in the standard R² sense.
- R² less than 0: Worse than that mean-prediction baseline.

Don't treat a high R² as proof that the model is reliable.

## Step 9: Visualize model performance

**A. Actual vs Predicted Prices**

```
plt.figure(figsize=(8, 6))plt.scatter(y_test, y_pred, alpha=0.4)# Perfect prediction reference lineminimum = min(y_test.min(), y_pred.min())maximum = max(y_test.max(), y_pred.max())plt.plot(    [minimum, maximum],    [minimum, maximum],    "r--")plt.xlabel("Actual Price")plt.ylabel("Predicted Price")plt.title("Actual vs Predicted House Prices")plt.show()
```

How to understand this graph:

- Each dot represents one house.
- X-axis represents actual price.
- Y-axis represents predicted price.
- Red dashed line represents perfect predictions.

The closer the dots are to the red line, the better the predictions.

**B. Residual Analysis**

Residual means the difference between actual and predicted values.

\\[ Residual = Actual - Predicted \\]

```
residuals = y_test - y_predplt.figure(figsize=(8, 5))plt.scatter(y_pred, residuals, alpha=0.4)plt.axhline(y=0, color="red", linestyle="--")plt.xlabel("Predicted Price")plt.ylabel("Residuals")plt.title("Residual Plot")plt.show()
```

Ideally, residuals should be randomly distributed around zero.

If you notice a pattern, it may indicate that the model is missing some important relationships.

## Step 10: Understand the learned coefficients

This is where we start understanding what our model has learned.

```
regressor = model.named_steps["regressor"]coefficients = pd.DataFrame({    "Feature": features,    "Coefficient": regressor.coef_})print(coefficients.sort_values(    by="Coefficient",    ascending=False))print("Intercept:", regressor.intercept_)
```

For example:

Suppose the coefficient of `sqft_living` is positive.

It means that, holding the other included features constant, a larger living area is associated with a higher predicted price.

Important: Coefficients are not necessarily causal effects. Their magnitude also depends on feature units and correlations between features.

---

# 5. Experiments – This is where real learning happens

Don't stop after training the model once.

I want you to perform these experiments and observe the differences.

## Experiment 1: Single feature vs multiple features

Train two models:

- Model A: Only `sqft_living`.
- Model B: All selected features.

Compare their MAE and R².

**Question:** Does adding more features always improve model performance?

---

## Experiment 2: Change training size

Try different train-test ratios:

- 90% training, 10% testing.
- 80% training, 20% testing.
- 70% training, 30% testing.

**Question:** How does training data size affect the model?

---

## Experiment 3: Remove features

Remove `bedrooms`, `sqft_lot` or `floors` one at a time.

**Question:** Does removing a feature improve or decrease performance?

---

## Experiment 4: Detect outliers\*\*Identify unusually expensive properties and compare performance with and without carefully investigated outliers.**Question:** How sensitive is Linear Regression to outliers?---## Experiment 5: Compare against a baseline\*\*Try a DummyRegressor that always predicts the training-set average price.**Question:** Does Linear Regression actually learn something useful beyond a simple average?

Here is the baseline code:

```
from sklearn.dummy import DummyRegressorbaseline = DummyRegressor(strategy="mean")baseline.fit(X_train, y_train)baseline_pred = baseline.predict(X_test)print(    "Baseline MAE:",    mean_absolute_error(y_test, baseline_pred))print(    "Linear Regression MAE:",    mean_absolute_error(y_test, y_pred))
```

# 6. What you should understand after this project

By the end, you should be able to explain:

- What is supervised learning?
- What is regression?
- What are independent and dependent variables?
- What is Linear Regression?
- How does a model learn coefficients?
- What is the cost function?
- What is MSE?
- What is the difference between MAE, MSE and RMSE?
- What is R²?
- Why do we split training and testing data?
- What is overfitting?
- What are residuals?
- How do features affect predictions?

## 7. Your project completion checklist

**Project 1 progress**

# /

---

## My recommendation for your learning process

Don't try to complete everything in one sitting.

Follow this order:

1. First run the code and understand the dataset.
2. Understand EDA and preprocessing.
3. Study Linear Regression mathematics and intuition.
4. Train and evaluate the model.
5. Perform experiments.
6. Write down your observations in your own words.

**One important challenge:** Before moving to Project 2, try explaining how Linear Regression learns the relationship between house features and price without looking at your notes.

When you finish, share your notebook or results here. I'll review your implementation, identify mistakes, explain unexpected results and suggest improvements before we move to Multiple Linear Regression.