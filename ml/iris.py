# The Iris dataset is referred to as a “toy dataset” because it has only 150 samples and four features. 
# The dataset describes 50 samples for each of three Iris flower species—Iris setosa, Iris versicolor and Iris 
# virginica. Each sample’s features are the sepal length, sepal width, petal 
# length and petal width, all measured in centimeters. The sepals are the larger outer parts of each flower 
# that protect the smaller inside petals before the flower buds bloom.

#EXERCISE
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# load the iris dataset and use classification
# to see if the expected and predicted species
# match up
iris = load_iris()

x_train, x_test, y_train, y_test = train_test_split(
    iris.data, iris.target, random_state=11
)

knn = KNeighborsClassifier()

knn.fit(X=x_train, y=y_train)

predicted = knn.predict(X=x_test)
expected = y_test


# display the shape of the data, target and target_names
print(iris.data.shape)
print(iris.target.shape)
print(iris.target_names.shape)

# display the first 10 predicted and expected results using
# the species names not the number (using target_names)
print("Predicted:")
print(iris.target_names[predicted[:10]])

print("Expected:")
print(iris.target_names[expected[:10]])

# display the values that the model got wrong
wrong = [(iris.target_names[p], iris.target_names[e])
         for (p, e) in zip(predicted, expected) if p != e]

print("Wrong predictions:")
print(wrong)

print(format(knn.score(x_test, y_test), ".2%"))

# visualize the data using the confusion matrix
confusion = confusion_matrix(y_true=expected, y_pred=predicted)

print(confusion)

confusion_df = pd.DataFrame(
    confusion.T,
    index=iris.target_names,
    columns=iris.target_names
)

figure = plt.figure(figsize=(7, 6))

axes = sns.heatmap(
    confusion_df,
    annot=True,
    fmt="d",
    cmap=plt.cm.nipy_spectral_r
)

axes.set_xlabel("Expected")
axes.set_ylabel("Predicted")

plt.tight_layout()
plt.show()
