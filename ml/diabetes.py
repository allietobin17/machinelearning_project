'''Using the Diabetes dataset in scikit-learn, answer the questions below
and create a scatterplot graph with a regression line.'''

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


diabetes = load_diabetes()

print(diabetes.DESCR)

# How many samples and how many features?
print("Data shape:", diabetes.data.shape)
print("Target shape:", diabetes.target.shape)
print("Feature names:", diabetes.feature_names)

# Feature s6 represents the blood sugar level (glu).

x_train, x_test, y_train, y_test = train_test_split(
    diabetes.data,
    diabetes.target,
    random_state=11
)

lr = LinearRegression()
lr.fit(X=x_train, y=y_train)

# Print out each coefficient.
for i, name in enumerate(diabetes.feature_names):
    print(f"{name}: {lr.coef_[i]}")

# Print out the intercept.
print(f"Intercept: {lr.intercept_}")

# Create a scatterplot of expected versus predicted values.
predicted = lr.predict(X=x_test)
expected = y_test

print("Predicted:", predicted[:5])
print("Expected:", expected[:5])

results = pd.DataFrame({
    "Expected": expected,
    "Predicted": predicted
})

figure = plt.figure(figsize=(9, 9))
axes = sns.scatterplot(
    data=results,
    x="Expected",
    y="Predicted",
    hue="Predicted",
    palette="cool",
    legend=False
)

start = min(expected.min(), predicted.min())
end = max(expected.max(), predicted.max())

axes.set_xlim(start, end)
axes.set_ylim(start, end)
axes.set_xlabel("Expected")
axes.set_ylabel("Predicted")
axes.set_title("Diabetes Linear Regression")

plt.plot([start, end], [start, end], color="red", label="Perfect predictions")
axes.legend()
plt.tight_layout()
plt.show()

