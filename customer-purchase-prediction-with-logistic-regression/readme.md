Great! We've completed all **7 Regression projects**. Now let's move to the next section of our Machine Learning roadmap: **Classification Algorithms**.

The next project is:

# **Project 8 — Logistic Regression: Customer Purchase Prediction**

Classification · Project 8 of 16

[Medium](https://images.openai.com/static-rsc-4/xcFSJClSEQKXnNmVEj_DlDE7WzRuEUSPA0tnA7m-xfqPsABEj2I2Fh9kzAdlL5jKwYsBabQ_wqdYXN6iIKktf93LpQHYieevYkhWXtPqzAqyjNV9caS5QJiKE5NWcJxU60XrfO4ujUZ1vdFyuDnZQQCqEVNOPvjQs8QMcptDX7Y?purpose=inline)

[medium.com](https://medium.com/%40ashineekesanam/logistic-regression-the-intuitive-guide-to-your-first-classification-model-626eccb74419?utm_source=chatgpt.com)

## **1. What are we going to build?**

Imagine an e-commerce company wants to predict whether a customer will purchase a product based on their behaviour.

We have information such as:

- Customer age
- Annual income
- Website visits
- Time spent on the website
- Previous purchases
- Product page views

Our model will predict:

- `1` → Customer purchases.
- `0` → Customer does not purchase.

This is a **binary classification problem**.

## **2. What will we learn?**

| Concept             | What you will understand                           |
| ------------------- | -------------------------------------------------- |
| Classification      | Predicting categories instead of continuous values |
| Logistic Regression | How probabilities are calculated                   |
| Sigmoid function    | How model outputs become probabilities             |
| Decision threshold  | How probabilities become class predictions         |
| Confusion matrix    | Correct and incorrect predictions                  |
| Accuracy            | Overall prediction correctness                     |
| Precision           | How many predicted positives are actually positive |
| Recall              | How many actual positives are identified           |
| F1-score            | Balance between precision and recall               |
| ROC-AUC             | How well a model separates two classes             |

## **3. Understand the difference first**

In regression, our output might be:

\\[ \text{House Price} = ₹45,00,000 \\]

In classification, our output might be:

\\[ P(\text{Purchase})=0.85 \\]

The model estimates an 85% probability of purchase.

With a threshold of 0.5:

- Probability ≥ 0.5 → Purchase (1).
- Probability < 0.5 → No purchase (0).

## **4. Understand Logistic Regression**

Despite its name, Logistic Regression is primarily used for classification.

It starts with a linear combination:

\\[ z=b+w_1x_1+w_2x_2+\cdots+w_nx_n \\]

Then applies the sigmoid function:

\\[ \sigma(z)=\frac{1}{1+e^{-z}} \\]

This maps the output into a value between 0 and 1.

**Sigmoid function**

Illustrative sigmoid curve. The output approaches 0 and 1 as the input changes.

## **5. Dataset and implementation**

We will generate a synthetic customer dataset first, just as we did in the earlier projects. This lets us control the patterns and understand how the classifier learns.

Our workflow will be:

1. Import libraries.
2. Generate the customer dataset.
3. Perform EDA.
4. Separate features and target.
5. Split training and testing data.
6. Preprocess numerical and categorical features.
7. Train Logistic Regression.
8. Evaluate with classification metrics.
9. Experiment with decision thresholds.
10. Tune hyperparameters and compare results.

We will also compare Logistic Regression with a `DummyClassifier` baseline.

## **6. Your first task — Create the dataset**

Start with these imports:

```python
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
```

Now generate the customer data:

```python
n = 2000

age = np.random.randint(18, 65, n)

annual_income = np.random.randint(15000, 150000, n)

website_visits = np.random.randint(1, 30, n)

time_on_website = np.random.uniform(1, 60, n)

previous_purchases = np.random.randint(0, 15, n)

product_page_views = np.random.randint(1, 25, n)

# Generate purchase probability
z = (
    -4
    + 0.025 * website_visits
    + 0.035 * time_on_website
    + 0.12 * previous_purchases
    + 0.08 * product_page_views
    + 0.00001 * annual_income
    - 0.015 * age
)

probability = 1 / (1 + np.exp(-z))

# Generate binary target
purchase = np.random.binomial(1, probability)

df = pd.DataFrame({
    "age": age,
    "annual_income": annual_income,
    "website_visits": website_visits,
    "time_on_website": time_on_website,
    "previous_purchases": previous_purchases,
    "product_page_views": product_page_views,
    "purchase": purchase
})

df.head()
```

Check the dataset:

```python
df.shape
```

```python
df.info()
```

```python
df.describe()
```

Check the class distribution:

```python
df["purchase"].value_counts(normalize=True)
```

Visualize it:

```python
sns.countplot(
    data=df,
    x="purchase"
)

plt.title("Customer Purchase Distribution")
plt.show()
```

**Important:** This is simulated data, not actual customer behaviour. The target is generated using a probability model, which makes it useful for understanding Logistic Regression.

## **7. What I want you to understand before the next step**

Think about these questions while exploring the dataset:

1. Why is this a classification problem rather than regression?
2. Why does Logistic Regression use a sigmoid function?
3. What is the difference between a predicted probability and a predicted class?
4. What happens if we change the classification threshold from 0.5 to 0.7?
5. Why might accuracy be misleading when one class is much more common than the other?

# **Step 7 — Data preprocessing**

Before training, separate the input features (`X`) and target (`y`).

```python
X = df.drop("purchase", axis=1)

y = df["purchase"]
```

Here:

- `X` contains customer information.
- `y` contains the purchase outcome (0 or 1).

### **Split the dataset**

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
```

**Why&#x20;**`stratify=y`**?**

Suppose our dataset contains:

- 70% customers who didn't purchase.
- 30% customers who purchased.

Stratification maintains approximately the same class distribution in both training and testing datasets.

This is particularly useful for classification problems.

## **Step 8 — Feature scaling**

Logistic Regression benefits from feature scaling because it uses an optimization algorithm to learn coefficients.

Our features have different ranges:

- Age: 18–65
- Annual income: 15,000–150,000
- Website visits: 1–30
- Time on website: 1–60

Without scaling, differences in feature magnitudes can affect optimization.

We'll use `StandardScaler`.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

**Important distinction:**

- `fit_transform()` learns scaling parameters from training data and transforms it.
- `transform()` applies those same parameters to testing data.

We never fit the scaler separately on test data because that would cause data leakage.

## **Step 9 — Train Logistic Regression**

Now let's train our first model.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

model.fit(X_train_scaled, y_train)
```

Our model has now learned the relationship between customer features and purchase probability.

### **Make predictions**

```python
y_pred = model.predict(X_test_scaled)

print("Predictions:")
print(y_pred[:20])
```

These are predicted classes:

- `0` → No purchase.
- `1` → Purchase.

But Logistic Regression also gives us probabilities.

```python
y_prob = model.predict_proba(X_test_scaled)

print(y_prob[:10])
```

Each row contains two probabilities:

`[Probability of class 0, Probability of class 1]`

For example:

```plaintext
[0.20, 0.80]
```

This means:

- 20% probability of no purchase.
- 80% probability of purchase.

The default classification threshold is 0.5.

```python
print("Predicted classes:", y_pred[:10])

print("Purchase probabilities:", y_prob[:10, 1])
```

## **Step 10 — Evaluate the model**

Classification evaluation is different from regression evaluation.

In regression, we used MAE, RMSE and R².

For classification, we will use:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred, zero_division=0))

print("Recall:", recall_score(y_test, y_pred, zero_division=0))

print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

print("ROC-AUC:", roc_auc_score(y_test, y_prob[:, 1]))
```

Let's also see the complete classification report:

```python
print(classification_report(y_test, y_pred))
```

## **Step 11 — Understand the confusion matrix**

A confusion matrix helps us understand what the model predicted correctly and incorrectly.

```python
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Purchase", "Purchase"],
    yticklabels=["No Purchase", "Purchase"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.show()
```

Understand its four components:

|            | Predicted No   | Predicted Yes  |
| ---------- | -------------- | -------------- |
| Actual No  | True Negative  | False Positive |
| Actual Yes | False Negative | True Positive  |

For our business problem:

- False Positive: Model predicts purchase, but customer doesn't purchase.
- False Negative: Model predicts no purchase, but customer actually purchases.

Both mistakes have different business implications.

## **Step 12 — Experiment with decision thresholds**

This is an important concept.

The model generates probabilities. We decide which probability should be considered a positive prediction.

Let's experiment with different thresholds.

```python
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

threshold_results = []

for threshold in thresholds:

    predictions = (y_prob[:, 1] >= threshold).astype(int)

    threshold_results.append({
        "Threshold": threshold,

        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

threshold_df
```

Visualize the results:

```python
plt.figure(figsize=(9, 5))

for metric in ["Accuracy", "Precision", "Recall", "F1"]:

    plt.plot(
        threshold_df["Threshold"],
        threshold_df[metric],
        marker="o",
        label=metric
    )

plt.xlabel("Decision Threshold")
plt.ylabel("Score")

plt.title("Performance at Different Decision Thresholds")

plt.legend()

plt.grid(alpha=0.3)

plt.show()
```

**Think about this:**

- What happens to recall as the threshold increases?
- Why might precision increase when the threshold increases?
- Which threshold would you choose if missing a potential customer is very costly?

There isn't one universally best threshold. It depends on the business objective.

## **Your next checkpoint**

Run Steps 7–12 and share these actual results:

1. Accuracy
2. Precision
3. Recall
4. F1-score
5. ROC-AUC
6. Your confusion matrix
7. Threshold comparison table

We'll interpret the results together, then move to **Step 13 — Baseline comparison, coefficient interpretation and hyperparameter tuning**.

The important thing is not simply getting a high accuracy score. It's understanding what the model is learning and what its mistakes tell us.