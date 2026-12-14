Let's move to **Project 3: Ice Cream Sales Prediction using Polynomial Regression**.

So far, we've explored Linear Regression with one or multiple features. Now we'll learn how to handle **nonlinear relationships** between input variables and target values.

# **Project 3 — Ice Cream Sales Prediction**

[Dondurma işi karlı mı? - Aradığınız cevap YaCevap’ta](https://images.openai.com/static-rsc-4/x_LNtGEHTuvvQSJcbMU11UhyTaJyJNJ6jeogfJ1AHFij7Kl-E_MbA7Aq_iK4ywP5D80ORf0MyOTwI0eurWDvxb4e_5JJsDThdXiK3FWPrexDTyjUJ7OtYqrN5IP-RzS9QpYPDNRtm3NGLkGHq7E_EK17daKveP3qvzu5OA40MhU?purpose=inline)

[yandex.com.tr](https://yandex.com.tr/yacevap/c/ekonomi-ve-finans/q/dondurma-isi-karli-mi-1007499198?utm_source=chatgpt.com)

Regression

Beginner → Intermediate

Polynomial Regression

## **1. Project objective**

Imagine you own an ice cream shop. You want to predict daily ice cream sales based on the outside temperature.

You collect data over several days:

- Temperature in Celsius.
- Ice cream sales in units.

Our objective is to build a model that predicts sales from temperature.

**The central question:** Does sales growth always follow a straight line as temperature increases?

Probably not. Sales may increase slowly at first, accelerate as the weather gets warmer, and eventually level off.

This is where Polynomial Regression becomes useful.

## **2. Understand the concept**

### **Linear Regression**

A linear model assumes:

\\[ y = b_0+b_1x \\]

It creates a straight-line relationship.

### **Polynomial Regression**

Polynomial Regression adds powers of the input variable:

\\[ y=b_0+b_1x+b_2x^2 \\]

For example:

- \\(x\\) = temperature
- \\(x^2\\) = temperature squared
- \\(y\\) = predicted ice cream sales

[Polynomial Regression. Polynomial regression is basically like… | by Divya Patil | Medium](https://images.openai.com/static-rsc-4/XcwTE9ATJtaxX-xfySWhjTJlFx08zifuSDHTfFBFBHc4eQcJf7FbsS2lQ7bApK2LMLXWcuSTPmFR6trBC37_saIVpyre2C-CpwGlF3ntQiufiXl3KAxXZAc_qBoy2s8mtuiaZBB4gRKsbcZqixucvGTOfxRE5w_N50cmgil97rA?purpose=inline)

[medium.com](https://medium.com/%40divyavpatil24/polynomial-regression-83779d0921d3?utm_source=chatgpt.com)

The important idea: Polynomial Regression still uses Linear Regression internally. We transform the input features into polynomial terms, then fit a linear model to those transformed features.

## **3. Dataset**

For this project, we'll initially generate a small synthetic dataset ourselves. This lets us understand the mathematical relationship before working with real-world data.

We'll later test the same workflow on an external dataset.

## **4. Step 1 — Import libraries**

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsfrom sklearn.model_selection import train_test_splitfrom sklearn.linear_model import LinearRegressionfrom sklearn.preprocessing import PolynomialFeaturesfrom sklearn.pipeline import Pipelinefrom sklearn.metrics import (    mean_absolute_error,    mean_squared_error,    r2_score)
```

## **5. Step 2 — Generate dataset**

```
np.random.seed(42)temperature = np.linspace(10, 40, 100)sales = (    5 * temperature    + 0.8 * temperature**2    + np.random.normal(0, 30, 100))df = pd.DataFrame({    "temperature": temperature,    "sales": sales})print(df.head())print(df.describe())
```

**Understand the code:**

- `np.linspace(10, 40, 100)` generates 100 temperature values between 10°C and 40°C.
- `0.8 * temperature**2` introduces a nonlinear relationship.
- `np.random.normal()` adds random noise to make the data more realistic.

Note that this is simulated data, not actual ice cream shop sales.

## **6. Step 3 — Visualize the dataset**

```
plt.figure(figsize=(8, 5))sns.scatterplot(    data=df,    x="temperature",    y="sales")plt.title("Temperature vs Ice Cream Sales")plt.xlabel("Temperature (°C)")plt.ylabel("Sales (units)")plt.show()
```

Observe the graph.

Ask yourself:

- Does the relationship look linear?
- Does sales growth accelerate at higher temperatures?
- Would a straight line fit the data accurately?

## **7. Step 4 — Prepare features and target**

```
X = df[["temperature"]]y = df["sales"]print("Feature shape:", X.shape)print("Target shape:", y.shape)
```

We have one input feature and one target variable.

## **8. Step 5 — Split the dataset**

```
X_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.20,    random_state=42)
```

We'll use the same 80/20 training and testing approach from previous projects.

## **9. Step 6 — Train a Linear Regression model**

First, build a simple linear model.

```
linear_model = LinearRegression()linear_model.fit(X_train, y_train)linear_pred = linear_model.predict(X_test)
```

Visualize the result:

```
plt.figure(figsize=(8, 5))plt.scatter(X, y, label="Actual data")plt.plot(    X,    linear_model.predict(X),    color="red",    label="Linear Regression")plt.xlabel("Temperature")plt.ylabel("Sales")plt.title("Linear Regression Fit")plt.legend()plt.show()
```

This is our baseline model.

## **10. Step 7 — Train Polynomial Regression**

Now comes the main concept.

We'll transform the original temperature feature into:

\\[ X = [x] \\]

\\[ X\_{poly} = [x,x^2,x^3] \\]

Then train a Linear Regression model on these transformed features.

```
poly_model = Pipeline([    (        "polynomial",        PolynomialFeatures(degree=2, include_bias=False)    ),    (        "regressor",        LinearRegression()    )])poly_model.fit(X_train, y_train)poly_pred = poly_model.predict(X_test)
```

**Why use a pipeline?**

It ensures the same feature transformation is applied during training and prediction.

## **11. Step 8 — Visualize Polynomial Regression**

```
X_curve = pd.DataFrame({    "temperature": np.linspace(10, 40, 200)})poly_curve = poly_model.predict(X_curve)plt.figure(figsize=(9, 5))plt.scatter(    X,    y,    alpha=0.5,    label="Actual data")plt.plot(    X_curve,    poly_curve,    color="red",    linewidth=2,    label="Polynomial Regression")plt.xlabel("Temperature (°C)")plt.ylabel("Sales")plt.legend()plt.title("Polynomial Regression Fit")plt.show()
```

Observe how the curve fits the relationship differently from the straight-line model.

## **12. Step 9 — Evaluate both models**

```
def evaluate_model(name, actual, predicted):    mae = mean_absolute_error(actual, predicted)    mse = mean_squared_error(actual, predicted)    rmse = np.sqrt(mse)    r2 = r2_score(actual, predicted)    print(f"\n{name}")    print("-------------------")    print("MAE:", round(mae, 3))    print("RMSE:", round(rmse, 3))    print("R2:", round(r2, 4))evaluate_model(    "Linear Regression",    y_test,    linear_pred)evaluate_model(    "Polynomial Regression",    y_test,    poly_pred)
```

Compare:

| Metric | Better result |
| ------ | ------------- |
| MAE    | Lower         |
| RMSE   | Lower         |
| R²     | Higher        |

Don't assume Polynomial Regression will always win. Its performance depends on the actual data relationship and polynomial degree.

## **13. Experiments — Understand model complexity**

This is the most important learning section.

Try polynomial degrees 1, 2, 3, 5 and 10.

```
degrees = [1, 2, 3, 5, 10]for degree in degrees:    model = Pipeline([        (            "polynomial",            PolynomialFeatures(                degree=degree,                include_bias=False            )        ),        (            "regressor",            LinearRegression()        )    ])    model.fit(X_train, y_train)    predictions = model.predict(X_test)    print(        f"Degree {degree} | "        f"MAE: {mean_absolute_error(y_test, predictions):.2f} | "        f"R2: {r2_score(y_test, predictions):.4f}"    )
```

### **What should you observe?**

**Underfitting**

[The Illusion of Edge: SMC, Survivorship Bias, and Market Reality | by Sentient Trading Society | Mar, 2026 | Medium](https://images.openai.com/static-rsc-4/08KzmiWNOlvTt94q5SNTWhU44dyOAIhyu7IjxhApcbIHLcx9AD29OeEpmmcCJeiq5m7fy4Ir4eQoZUSZMMpjDTkXjSWCYU16fDJI-2dQgDrQxF9zwyVW_O8m7ZjqeCDW2fwusORK5Yyb1f_x5O3LmnOg0oXqMSlfziPL2O5z3T4?purpose=inline)

[medium.com](https://medium.com/%40SentientTradingSociety/the-illusion-of-edge-smc-survivorship-bias-and-market-reality-ae7873ef154d?utm_source=chatgpt.com)

The model is too simple to capture the relationship.

**Good fit**

[Advanced Guide: Polynomial Regression with Neural Networks Using Python on the California Dataset | by Ernane Domingues | Medium](https://images.openai.com/static-rsc-4/E04Ek3QrULULW25CQo4Fe-nFIAZ_J-rIoSQ-8918leRUeMDGq8XyqoI_QKoUHaFgRiLm01vqONmeYRjn23N8pFQ8eie5jvUhSPz-GwnKrfNaTj1iyhE6YBdwSKZpgJpm14jZwLKgkm7lP3A6nZTzfGw1pH0yc0Hf29E8BN1LVqI?purpose=inline)

[medium.com](https://medium.com/%40ernanedomingues/advanced-guide-polynomial-regression-with-neural-networks-using-python-on-the-california-dataset-84c63348bad6?utm_source=chatgpt.com)

The model captures the underlying pattern reasonably well.

**Overfitting**

[Overfitting : qu’est-ce qu’est ? Comment l’éviter ?](https://images.openai.com/static-rsc-4/KbrjSi1TqhhJQCTz_pJYFBzN88D9UnLtawfo8IqOOOXxgZSDc4tClq5_ipKFDnX_9gkzGrDW2p2m-HHt5QVJCgVYeamambi5sXE-HJHAhgzKGi5Hn8FuQaJ6W77Xr3cMyxn_gt0xnkG0WBFN3V8iSLgaPrCGk_xRHfJ95lvZ1H0?purpose=inline)

[liora.io](https://liora.io/overfitting-tout-savoir?utm_source=chatgpt.com)

The model becomes excessively complex and may learn noise rather than the underlying pattern.

This introduces an important machine learning concept: **the bias-variance trade-off**.

A model that fits training data extremely well may still perform poorly on unseen data.

## **14. Project challenges**

After completing the basic implementation, try these:

1. Generate a dataset with a cubic relationship.
2. Add more random noise and observe how model performance changes.
3. Compare polynomial degrees using training and testing scores.
4. Try a larger dataset with a different nonlinear pattern.
5. Investigate why a high-degree polynomial can produce unrealistic predictions outside the training temperature range.

## **15. Completion checklist**

**Project 3 progress**

# **0%**

Generate and inspect the dataset

Visualize temperature vs sales

Train Linear Regression

Train Polynomial Regression

Compare both models

Experiment with polynomial degrees

Understand underfitting and overfitting

Compare training and testing performance

Document observations

**Your learning objective:** Don't just make Polynomial Regression work. Understand why a linear model fails to capture certain relationships, how polynomial feature transformation helps, and why increasing model complexity can sometimes make predictions worse.

Once you've completed this project, we'll move to **Project 4: Ridge Regression — House Price Prediction with Regularization**, where you'll learn how to control model complexity and reduce overfitting.