
# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 2. Import Iris dataset
from sklearn.datasets import load_iris

# 3. Import ML functions
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 4. Load dataset
iris = load_iris()

# 5. Separate input and output
X = iris.data
y = iris.target

# 6. Display dataset information
print("Features:")
print(X[:5])

print("\nTarget:")
print(y[:5])

print("\nFlower Names:")
print(iris.target_names)

# 7. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("\nTesting Data:", X_test.shape)

# 8. Create ML model
model = DecisionTreeClassifier(random_state=42)

# 9. Train model
model.fit(X_train, y_train)

print("\nModel Training is completed")

# 10. Predict test data
y_pred = model.predict(X_test)

print("\nActual Values:")
print(y_test)

print("\nPredicted Values:")
print(y_pred)

# 11. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# 12. Predict a new flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\nNew Flower Prediction:")
print(iris.target_names[prediction[0]])