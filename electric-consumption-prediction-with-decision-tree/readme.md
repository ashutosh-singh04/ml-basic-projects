# **Project 7 — Decision Tree Regression: Electricity Consumption Prediction**

Regression · Project 7 of 16

In our previous projects, we explored Linear, Polynomial, Ridge, Lasso and Elastic Net regression.

Now we are moving towards a different approach: **Decision Tree Regression**.

Instead of learning a mathematical equation to predict a value, a decision tree learns a collection of rules from the data.

For example:

- Is the temperature greater than 30°C?
- Is the household size greater than 4?
- Are more than 3 appliances being used?
- Is the household occupied?

Based on these conditions, the model makes a prediction.

## **1. What will we learn?**

By completing this project, you should understand:

1. What a decision tree is and how it works.
2. How a tree decides where to split data.
3. What root nodes, decision nodes and leaf nodes mean.
4. How a regression tree predicts continuous values.
5. How to control tree complexity.
6. Why decision trees overfit.
7. How to compare a decision tree with Linear Regression.
8. How to tune a decision tree using cross-validation.

## **2. Understand the concept first**

Imagine we want to predict a household's electricity consumption.

We have these input features:

| Feature               | Example |
| --------------------- | ------- |
| Temperature           | 35°C    |
| Household members     | 5       |
| AC units              | 2       |
| Fans                  | 4       |
| Occupancy hours       | 14      |
| Washing machine usage | 2 hours |

Our target is electricity consumption in kWh.

A decision tree might learn rules similar to these:

## **Simplified decision tree**

**Temperature > 30°C?**

Root node

**Yes**

**AC units > 1?**

**High consumption**

# **24 kWh**

**No**

**Members > 3?**

**Lower consumption**

# **10 kWh**

Illustrative rules and values, not a trained model.

The tree repeatedly divides the dataset into smaller groups using conditions.

### **Important terminology**

- **Root node:** The first decision in the tree.
- **Decision node:** A node that splits data using a condition.
- **Leaf node:** The final node that produces a prediction.
- **Depth:** The number of decision levels from root to leaf.

### **How does a regression tree predict?**

Suppose a leaf contains these electricity consumption values:

`10, 12, 14, 16, 18`

The tree predicts their average:

\\[ \text{Prediction}=\frac{10+12+14+16+18}{5}=14 \\]

This is a key difference from linear regression: a regression tree produces piecewise-constant predictions.

## **3. Dataset creation**

For this project, we will initially generate a synthetic electricity consumption dataset.

Why synthetic data?

Because we can control the relationships between features and consumption. This helps us understand how the tree learns patterns before working with real-world data.

Our dataset will contain 2,000 household observations.

Features:

- Temperature
- Household members
- AC units
- Fans
- Refrigerator
- Washing machine usage
- Occupancy hours
- Weekend indicator

Target: `electricity_consumption`

### **Step 1 — Import libraries**

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_splitfrom sklearn.tree import DecisionTreeRegressor, plot_treefrom sklearn.linear_model import LinearRegressionfrom sklearn.dummy import DummyRegressorfrom sklearn.metrics import (    mean_absolute_error,    mean_squared_error,    r2_score)np.random.seed(42)
```

**Why these libraries?**

- NumPy: Generate numerical data.
- Pandas: Manage the dataset.
- Matplotlib and Seaborn: Visualize patterns.
- Scikit-learn: Train and evaluate models.

### **Step 2 — Generate the dataset**

```
n = 2000temperature = np.random.uniform(15, 42, n)household_members = np.random.randint(1, 7, n)ac_units = np.random.randint(0, 4, n)fans = np.random.randint(1, 7, n)refrigerator = np.random.randint(0, 3, n)washing_machine_hours = np.random.uniform(0, 4, n)occupancy_hours = np.random.uniform(4, 24, n)is_weekend = np.random.randint(0, 2, n)# Electricity consumption formulaconsumption = (    2    + temperature * 0.25    + household_members * 1.2    + ac_units * temperature * 0.45    + fans * 0.4    + refrigerator * 1.5    + washing_machine_hours * 0.8    + occupancy_hours * 0.25    + is_weekend * 1.5    + np.random.normal(0, 2, n))df = pd.DataFrame({    "temperature": temperature,    "household_members": household_members,    "ac_units": ac_units,    "fans": fans,    "refrigerator": refrigerator,    "washing_machine_hours": washing_machine_hours,    "occupancy_hours": occupancy_hours,    "is_weekend": is_weekend,    "electricity_consumption": consumption})df.head()
```

Notice that electricity consumption depends on multiple features and some relationships are non-linear.

For example:

```
ac_units * temperature * 0.45
```

The effect of AC usage increases with temperature. This interaction is useful for understanding why a tree can capture patterns that a simple linear model may not represent without additional feature engineering.

**Important:** This is simulated data. The relationships are deliberately designed for learning, not to represent actual household electricity consumption.

### **Step 3 — Explore the dataset**

```
df.shape
```

```
df.info()
```

```
df.describe()
```

Check missing values:

```
df.isnull().sum()
```

Visualize feature relationships:

```
plt.figure(figsize=(8, 5))sns.scatterplot(    data=df,    x="temperature",    y="electricity_consumption",    alpha=0.5)plt.title("Temperature vs Electricity Consumption")plt.show()
```

Visualize the target distribution:

```
plt.figure(figsize=(8, 5))sns.histplot(    df["electricity_consumption"],    kde=True)plt.title("Electricity Consumption Distribution")plt.xlabel("Consumption (kWh)")plt.show()
```

Explore the correlation matrix:

```
plt.figure(figsize=(10, 7))sns.heatmap(    df.corr(),    annot=True,    cmap="coolwarm",    fmt=".2f")plt.title("Feature Correlation")plt.show()
```

**Think about these questions:**

1. Which features appear most strongly associated with electricity consumption?
2. Does temperature have a linear relationship with consumption?
3. Why might AC units and temperature together matter more than either feature alone?

## **4. Prepare data for training**

Separate independent and dependent variables.

```
X = df.drop("electricity_consumption", axis=1)y = df["electricity_consumption"]
```

Split into training and testing datasets:

```
X_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.2,    random_state=42)print("Training shape:", X_train.shape)print("Testing shape:", X_test.shape)
```

We use 80% for training and 20% for testing.

Unlike Ridge, Lasso and Elastic Net, a standard decision tree does not require feature scaling. It makes decisions based on feature thresholds, so different measurement units do not create the same problem they create for coefficient-based regularization.

## **5. Train your first Decision Tree Regressor**

```
tree_model = DecisionTreeRegressor(    random_state=42)tree_model.fit(X_train, y_train)y_pred = tree_model.predict(X_test)
```

That's it. We have trained our first decision tree.

But we haven't controlled its complexity yet. This will become important when we study overfitting.

## **6. Evaluate the model**

Let's create a reusable evaluation function.

```
def evaluate_model(name, y_true, y_pred):    mae = mean_absolute_error(y_true, y_pred)    mse = mean_squared_error(y_true, y_pred)    rmse = np.sqrt(mse)    r2 = r2_score(y_true, y_pred)    print(f"\n{name}")    print("-------------------------")    print("MAE:", round(mae, 3))    print("MSE:", round(mse, 3))    print("RMSE:", round(rmse, 3))    print("R2 Score:", round(r2, 3))evaluate_model(    "Decision Tree Regression",    y_test,    y_pred)
```

Now compare training and testing performance:

```
train_pred = tree_model.predict(X_train)evaluate_model(    "Training Performance",    y_train,    train_pred)evaluate_model(    "Testing Performance",    y_test,    y_pred)
```

**Observe the difference.**

If training performance is nearly perfect but testing performance is significantly worse, the model may be overfitting.

Why does this happen?

A decision tree can keep splitting the training dataset until it learns very specific patterns, including noise.

## **7. Visualize the decision tree**

This is one of the most important parts of the project.

```
plt.figure(figsize=(22, 12))plot_tree(    tree_model,    feature_names=X.columns,    filled=True,    rounded=True,    max_depth=3,    fontsize=9)plt.title("Decision Tree Regression")plt.show()
```

We use `max_depth=3` only for visualization. It does not change the trained model.

Try understanding:

- Which feature is selected at the root?
- What threshold is used?
- How do the branches divide the data?
- What does the value inside a leaf represent?

The tree chooses splits that reduce the variation of target values within the resulting groups.

## **8. Understand how a tree selects a split**

For regression, a common criterion is squared error reduction.

Imagine a parent node contains:

`10, 12, 14, 16, 18`

Its mean is 14.

A possible split creates two groups:

- Left: `10, 12`
- Right: `14, 16, 18`

The tree evaluates how much the weighted squared error decreases after this split.

It searches for a feature and threshold that produce the greatest improvement.

This is a greedy process: the algorithm chooses the best split at the current node rather than searching every possible complete tree.

## **9. Experiment with tree complexity**

This is where you will understand the real power of Decision Tree Regression.

The most important hyperparameters are:

| Parameter           | Meaning                                      |
| ------------------- | -------------------------------------------- |
| `max_depth`         | Maximum depth of the tree                    |
| `min_samples_split` | Minimum samples needed to split a node       |
| `min_samples_leaf`  | Minimum samples allowed in a leaf            |
| `max_features`      | Number of features considered for each split |

Let's experiment with maximum depth.

```
depth_values = [1, 2, 3, 4, 5, 7, 10, 15, None]results = []for depth in depth_values:    model = DecisionTreeRegressor(        max_depth=depth,        random_state=42    )    model.fit(X_train, y_train)    train_score = model.score(X_train, y_train)    test_score = model.score(X_test, y_test)    results.append({        "max_depth": str(depth),        "train_r2": train_score,        "test_r2": test_score    })results_df = pd.DataFrame(results)results_df
```

Visualize the results:

```
plt.figure(figsize=(9, 5))plt.plot(    results_df["max_depth"],    results_df["train_r2"],    marker="o",    label="Training R2")plt.plot(    results_df["max_depth"],    results_df["test_r2"],    marker="o",    label="Testing R2")plt.xlabel("Maximum Depth")plt.ylabel("R2 Score")plt.title("Decision Tree: Depth vs Performance")plt.legend()plt.show()
```

Observe what happens as depth increases.

Usually:

- Very shallow tree → underfitting.
- Moderate depth → potentially better generalization.
- Very deep tree → increased risk of overfitting.

Do not assume that a particular depth will be best. Your actual results will tell you.

## **10. Compare Decision Tree with other models**

A decision tree should not be evaluated in isolation.

Let's compare it with a simple baseline and Linear Regression.

```
models = {    "Dummy Regressor": DummyRegressor(strategy="mean"),    "Linear Regression": LinearRegression(),    "Decision Tree": DecisionTreeRegressor(        max_depth=5,        random_state=42    )}comparison = []for name, model in models.items():    model.fit(X_train, y_train)    predictions = model.predict(X_test)    comparison.append({        "Model": name,        "MAE": mean_absolute_error(y_test, predictions),        "RMSE": np.sqrt(            mean_squared_error(y_test, predictions)        ),        "R2": r2_score(y_test, predictions)    })comparison_df = pd.DataFrame(comparison)comparison_df
```

Interpret the results:

- Dummy Regressor gives you a baseline.
- Linear Regression learns a linear relationship.
- Decision Tree learns threshold-based rules and nonlinear patterns.

A more complex model is not automatically a better model.

## **11. Feature importance**

Decision trees provide an estimate of how much each feature contributes to reducing impurity across the tree.

```
importance = pd.DataFrame({    "feature": X.columns,    "importance": tree_model.feature_importances_})importance = importance.sort_values(    by="importance",    ascending=False)print(importance)
```

Visualize:

```
plt.figure(figsize=(9, 5))sns.barplot(    data=importance,    x="importance",    y="feature")plt.title("Decision Tree Feature Importance")plt.show()
```

One caution: impurity-based feature importance can favor features with many possible split points. Correlated features can also share or distort importance. It is not proof of causation.

## **12. Hyperparameter tuning**

Once you understand the effect of depth, let's use GridSearchCV to search for a better configuration.

```
from sklearn.model_selection import GridSearchCVparam_grid = {    "max_depth": [2, 3, 4, 5, 7, 10, None],    "min_samples_split": [2, 5, 10, 20],    "min_samples_leaf": [1, 2, 5, 10],    "max_features": [None, "sqrt", 0.8]}grid_search = GridSearchCV(    estimator=DecisionTreeRegressor(        random_state=42    ),    param_grid=param_grid,    cv=5,    scoring="neg_mean_absolute_error",    n_jobs=-1,    verbose=1)grid_search.fit(X_train, y_train)
```

Check the best configuration:

```
print("Best Parameters:")print(grid_search.best_params_)print("\nBest CV MAE:")print(-grid_search.best_score_)
```

Evaluate the final tuned model on the test set:

```
best_tree = grid_search.best_estimator_final_predictions = best_tree.predict(X_test)evaluate_model(    "Tuned Decision Tree",    y_test,    final_predictions)
```

Remember: GridSearchCV uses cross-validation on training data. The test set should remain untouched until final evaluation.

## **13. Practical challenges**

After completing the main notebook, try these experiments:

1. Train a tree with `max_depth=2`. Study its simplicity.
2. Train a tree without setting `max_depth`. Observe the training and testing scores.
3. Increase `min_samples_leaf` and observe how the tree changes.
4. Remove temperature and AC units. Compare the results.
5. Compare feature importance before and after removing a feature.
6. Compare the best tuned tree against Linear Regression.

For an additional challenge, predict electricity consumption for a new household:

```
new_household = pd.DataFrame([{    "temperature": 35,    "household_members": 5,    "ac_units": 2,    "fans": 4,    "refrigerator": 1,    "washing_machine_hours": 2,    "occupancy_hours": 14,    "is_weekend": 1}])prediction = best_tree.predict(new_household)print(    "Predicted electricity consumption:",    round(prediction[0], 2),    "kWh")
```

## **14. What you should understand before moving ahead**

**Project 7 completion checklist**

0 of 9 completed

0%

Understand root, decision and leaf nodes

Understand how regression trees make predictions

Understand variance reduction and greedy splitting

Train and evaluate a DecisionTreeRegressor

Visualize and interpret a decision tree

Experiment with max_depth and min_samples_leaf

Identify underfitting and overfitting

Compare Dummy, Linear Regression and Decision Tree

Perform hyperparameter tuning with GridSearchCV

## **15. Important theoretical takeaways**

| Concept          | Remember                                 |
| ---------------- | ---------------------------------------- |
| Scaling          | Not required for standard decision trees |
| Prediction       | Mean target value in a regression leaf   |
| Splitting        | Reduces target variation                 |
| Tree depth       | Controls complexity                      |
| Overfitting      | A major risk for deep trees              |
| Interpretability | Rules are relatively easy to inspect     |
| Limitation       | Predictions are piecewise constant       |

**One important connection:** Decision trees are the foundation of ensemble methods such as Random Forest, AdaBoost and Gradient Boosting. Once you understand how one tree learns, understanding how many trees work together becomes much easier.

### **Your first task**

Start by running Steps 1–4 and inspect the dataset and visualizations. Then train the initial tree and share:

- Training R²
- Testing R²
- MAE and RMSE
- Your decision tree visualization, if possible

We will interpret your actual results, understand whether the model is overfitting, and discuss the reasoning behind the next experiment before moving forward.