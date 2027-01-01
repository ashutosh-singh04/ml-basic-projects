Great! We've completed our first classification project: **Logistic Regression — Customer Purchase Prediction**.

Now let's move to the next algorithm in our roadmap.

# **Project 9 — K-Nearest Neighbors (KNN): Handwritten Digit Classification**

Classification · Project 9 of 16

[MNIST Digits Classification with numpy only  - Valentyn Sichkar](https://images.openai.com/static-rsc-4/z5F7oXFloXmWSmhM6PHzYc6qcZnjPgV9YHlPSGKK9rFYuq6pRoGANGtUE51lS0Po3j9EYBAEmxzEvEct2o6ZOCLsZEjxAZIBG428O4LUQFO6M5_-xpYPDnCbgYqxikzptHeR_VICFTurFH1A-CpPTHvaYzNtObD8HcDIOgafun8?purpose=inline)

[sichkar-valentyn.github.io](https://sichkar-valentyn.github.io/mnist/?utm_source=chatgpt.com)

## **1. What are we going to build?**

We will build a model that recognizes handwritten digits (0–9).

For example, when someone provides an image of a handwritten digit, our model should predict whether it represents:

- 0
- 1
- 2
- ...
- 9

This is a **multi-class classification problem** because there are ten possible output classes.

We'll use the built-in handwritten digits dataset from Scikit-learn.

## **2. Understand K-Nearest Neighbors first**

KNN is an instance-based, distance-based learning algorithm.

Its basic idea is simple:

**Similar data points are likely to belong to the same class.**

Suppose we have a new data point whose class is unknown.

KNN:

1. Calculates the distance between the new point and existing training points.
2. Finds the K nearest neighbors.
3. Looks at their classes.
4. Predicts the majority class among those neighbors.

For example, if `K = 5`:

- 3 nearest neighbors belong to class A.
- 2 nearest neighbors belong to class B.

The predicted class is A.

[K-Nearest Neighbors (KNN): A Simple Yet Powerful Machine Learning Algorithm | by SamriddhiRuhela | Medium](https://images.openai.com/static-rsc-4/-UxuLGqx3F4IE4CFtz2MBhNlq5tNtY98hggMQbLO19QRdY5RfG5ZJ55iRNjG9VPDm1L1vVsQ8h4BdbhUw0HJITBhjbjxl4KdrH_AzCLyTy_sVlbze_M1nYkPoaIiQwiIDfr7GZCjPPeST4Ubd1kgYHzfuWYp-unUPbJKlIq-WUQ?purpose=inline)

[medium.com](https://medium.com/%40ruhelasamridhi/k-nearest-neighbors-knn-a-simple-yet-powerful-machine-learning-algorithm-c3a3bd83057a?utm_source=chatgpt.com)

## **3. Dataset information**

The Scikit-learn digits dataset contains:

| Property          | Description       |
| ----------------- | ----------------- |
| Total samples     | 1,797             |
| Number of classes | 10                |
| Image dimensions  | 8 × 8 pixels      |
| Pixel values      | 0–16              |
| Features          | 64 pixel values   |
| Target            | Digit from 0 to 9 |

Each handwritten digit is represented by 64 numerical pixel values.

## **4. Step 1 — Import libraries**

```python
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
```

## **5. Step 2 — Load the dataset**

```python
digits = load_digits()

X = digits.data
y = digits.target

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Classes:", np.unique(y))
```

Here:

- `X` contains flattened pixel values.
- `y` contains the actual digit labels.

Each row in `X` represents one image with 64 pixel features.

## **6. Step 3 — Understand the image data**

Let's inspect one sample.

```python
print("First image pixel values:")

print(X[0])

print("\nActual digit:")

print(y[0])
```

The original image is an 8 × 8 matrix.

```python
print(digits.images[0])
```

## **7. Step 4 — Visualize handwritten digits**

Let's display the first 25 handwritten digits.

```python
plt.figure(figsize=(10, 8))

for i in range(25):

    plt.subplot(5, 5, i + 1)

    plt.imshow(
        digits.images[i],
        cmap="gray_r"
    )

    plt.title(f"Label: {digits.target[i]}")

    plt.axis("off")

plt.tight_layout()
plt.show()
```

Now visualize the distribution of all digit classes.

```python
plt.figure(figsize=(9, 5))

sns.countplot(
    x=y,
    hue=y,
    palette="viridis",
    legend=False
)

plt.title("Distribution of Handwritten Digits")

plt.xlabel("Digit")

plt.ylabel("Number of Samples")

plt.show()
```

## **8. Step 5 — Visualize one digit as a pixel matrix**

This will help you understand what the algorithm actually receives.

```python
sample_index = 10

plt.figure(figsize=(5, 5))

sns.heatmap(
    digits.images[sample_index],
    annot=True,
    cmap="gray_r",
    cbar=True
)

plt.title(
    f"Pixel Representation of Digit: {digits.target[sample_index]}"
)

plt.show()
```

Each cell represents a pixel intensity. KNN does not directly understand the visual meaning of a digit; it compares the numerical feature vectors.

## **What I want you to understand before proceeding**

After running these steps, think about three questions:

1. How can an 8 × 8 image be represented as 64 numerical features?
2. If two handwritten images represent the same digit, why might their pixel values still be different?
3. Why might calculating distance between pixel values help us recognize a digit?

Let's continue with **Project 9 — K-Nearest Neighbors (KNN): Handwritten Digit Classification**.

We have loaded the dataset and visualized the handwritten digits. Now let's understand how KNN measures similarity and prepare the data for training.

# **Step 9 — Understand distance calculation**

KNN works by calculating the distance between data points.

Remember, each handwritten digit is represented by 64 pixel values.

Suppose we have two simplified images represented by four pixel values:

```python
point_a = np.array([1, 2, 3, 4])

point_b = np.array([2, 3, 4, 5])
```

How do we calculate their similarity?

### **1. Euclidean distance**

This is the straight-line distance between two points.

\\[ d(A,B)=\sqrt{\sum\_{i=1}^{n}(A_i-B_i)^2} \\]

Python implementation:

```python
euclidean_distance = np.sqrt(
    np.sum((point_a - point_b) ** 2)
)

print("Euclidean Distance:", euclidean_distance)
```

### **2. Manhattan distance**

This calculates the sum of absolute differences between corresponding values.

\\[ d(A,B)=\sum\_{i=1}^{n}|A_i-B_i| \\]

```python
manhattan_distance = np.sum(
    np.abs(point_a - point_b)
)

print("Manhattan Distance:", manhattan_distance)
```

### **Compare both distances**

```python
print("Euclidean:", euclidean_distance)

print("Manhattan:", manhattan_distance)
```

For our digit classification project, we'll initially use Euclidean distance.

## **Step 10 — Split the dataset**

Before training, divide our dataset into training and testing sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training shape:", X_train.shape)

print("Testing shape:", X_test.shape)
```

Why stratify?

We have ten digit classes, from 0 to 9. Stratification helps preserve their proportions in both training and testing sets.

## **Step 11 — Feature scaling**

KNN is highly dependent on distance calculations.

If one feature has a much larger numerical range than another, it can disproportionately affect the distance.

In our digits dataset, pixel values are all between 0 and 16, so the feature ranges are already consistent.

However, let's apply `StandardScaler` and understand the standard KNN workflow.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

**Important:** Fit the scaler only on training data. Apply its learned transformation to test data.

## **Step 12 — Train our first KNN model**

Now let's train our first classifier.

```python
from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(
    n_neighbors=5,
    metric="euclidean"
)

knn_model.fit(
    X_train_scaled,
    y_train
)
```

Let's understand these parameters:

| Parameter            | Meaning                                          |
| -------------------- | ------------------------------------------------ |
| `n_neighbors=5`      | Consider the five closest training samples       |
| `metric="euclidean"` | Use Euclidean distance                           |
| `weights="uniform"`  | Each neighbor gets equal voting weight (default) |

One important difference from Logistic Regression:

**KNN does not learn a traditional set of coefficients during training.**

It stores the training examples and uses them to classify new observations when predictions are requested.

This is why KNN is called a *lazy learning algorithm*.

## **Step 13 — Make predictions**

```python
y_pred = knn_model.predict(X_test_scaled)

print("Actual labels:", y_test[:20])

print("Predicted labels:", y_pred[:20])
```

Let's inspect the predicted probabilities as well.

```python
y_prob = knn_model.predict_proba(X_test_scaled)

print("Probabilities for first sample:")

print(y_prob[0])
```

There are ten probability values, one for each digit class.

With uniform weights, these represent the proportion of the five nearest neighbors belonging to each class.

## **Step 14 — Evaluate the model**

Let's calculate our classification metrics.

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(
    "Precision:",
    precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )
)

print(
    "Recall:",
    recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )
)

print(
    "F1 Score:",
    f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )
)
```

Why `average="weighted"`?

Because we have ten classes. Instead of calculating one binary classification score, weighted averaging combines the scores for all ten classes, taking each class's sample count into account.

### **Classification report**

```python
print(
    classification_report(
        y_test,
        y_pred
    )
)
```

### **Confusion matrix**

```python
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted Digit")

plt.ylabel("Actual Digit")

plt.title("KNN Confusion Matrix")

plt.show()
```

Look at the diagonal values. These represent correctly classified samples.

Values outside the diagonal represent classification mistakes.

## **Step 15 — Visualize actual vs predicted digits**

Let's see how the model performs on individual handwritten images.

```python
plt.figure(figsize=(12, 8))

for i in range(20):

    plt.subplot(4, 5, i + 1)

    plt.imshow(
        digits.images[np.where(
            np.all(X == X_test[i], axis=1)
        )[0][0]],
        cmap="gray_r"
    )

    plt.title(
        f"Actual: {y_test[i]}\nPredicted: {y_pred[i]}",
        color="green" if y_test[i] == y_pred[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()

plt.show()
```

A simpler and more reliable way to visualize the corresponding test images is to retain their original indices when splitting. Let's use that approach instead:

```python
indices = np.arange(len(y))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

plt.figure(figsize=(12, 8))

for i, idx in enumerate(test_idx[:20]):

    plt.subplot(4, 5, i + 1)

    plt.imshow(
        digits.images[idx],
        cmap="gray_r"
    )

    actual = y[idx]
    predicted = knn_model.predict(
        X_test_scaled[i].reshape(1, -1)
    )[0]

    plt.title(
        f"Actual: {actual} | Pred: {predicted}",
        color="green" if actual == predicted else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
```

*Note: This second visualization uses the same random split settings and shows the correct corresponding test images.*