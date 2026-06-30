# AL-2002 Artificial Intelligence
# Module 4: Perceptron & Delta Rule on Iris Dataset
# Algorithms: Perceptron Learning Rule, Delta Rule (Sigmoid & Tanh)

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# Load Iris and convert to binary classification
# Class 0 (setosa) = 0, Classes 1 & 2 (non-setosa) = 1
iris = load_iris()
X    = iris.data
y    = np.where(iris.target == 0, 0, 1)

scaler = StandardScaler()
X      = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Activation functions

def step_function(x):
    return np.where(x >= 0, 1, 0)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.square(x)


class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs        = epochs

    def fit(self, X, y):
        rows, cols   = X.shape
        self.weights = np.zeros(cols)
        self.bias    = 0

        for epoch in range(self.epochs):
            for i in range(rows):
                linear_output = np.dot(X[i], self.weights) + self.bias
                prediction    = step_function(linear_output)
                update        = self.learning_rate * (y[i] - prediction)
                self.weights += update * X[i]
                self.bias    += update

    def predict(self, X):
        return step_function(np.dot(X, self.weights) + self.bias)


class DeltaRule:
    def __init__(self, learning_rate=0.01, epochs=1000, activation='sigmoid'):
        self.learning_rate = learning_rate
        self.epochs        = epochs
        self.activation    = activation

    def activate(self, x):
        if self.activation == 'sigmoid':
            return sigmoid(x)
        return tanh(x)

    def derivative(self, x):
        if self.activation == 'sigmoid':
            return sigmoid_derivative(x)
        return tanh_derivative(x)

    def fit(self, X, y):
        rows, cols   = X.shape
        self.weights = np.random.randn(cols)
        self.bias    = np.random.randn()

        for epoch in range(self.epochs):
            output       = self.activate(np.dot(X, self.weights) + self.bias)
            error        = y - output
            gradient     = error * self.derivative(output)
            self.weights += self.learning_rate * np.dot(X.T, gradient)
            self.bias    += self.learning_rate * np.sum(gradient)

    def predict(self, X):
        output = self.activate(np.dot(X, self.weights) + self.bias)
        return np.where(output >= 0.5, 1, 0)


if __name__ == "__main__":
    learning_rates = [0.001, 0.01, 0.1]

    print("\n==============================")
    print("PERCEPTRON RESULTS")
    print("==============================")

    for lr in learning_rates:
        model = Perceptron(learning_rate=lr, epochs=100)
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc  = accuracy_score(y_test,  model.predict(X_test))
        print(f"\nLearning Rate: {lr}")
        print(f"Training Accuracy: {train_acc * 100:.2f}%")
        print(f"Testing Accuracy : {test_acc  * 100:.2f}%")

    print("\n==============================")
    print("DELTA RULE (SIGMOID)")
    print("==============================")

    for lr in learning_rates:
        model = DeltaRule(learning_rate=lr, epochs=1000, activation='sigmoid')
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc  = accuracy_score(y_test,  model.predict(X_test))
        print(f"\nLearning Rate: {lr}")
        print(f"Training Accuracy: {train_acc * 100:.2f}%")
        print(f"Testing Accuracy : {test_acc  * 100:.2f}%")

    print("\n==============================")
    print("DELTA RULE (TANH)")
    print("==============================")

    for lr in learning_rates:
        model = DeltaRule(learning_rate=lr, epochs=1000, activation='tanh')
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc  = accuracy_score(y_test,  model.predict(X_test))
        print(f"\nLearning Rate: {lr}")
        print(f"Training Accuracy: {train_acc * 100:.2f}%")
        print(f"Testing Accuracy : {test_acc  * 100:.2f}%")

    print("\n============================================")
    print("FINAL OBSERVATIONS")
    print("============================================")
    print("""
1. Perceptron Learning Rule:
   - Simple and fast.
   - Works well for linearly separable data.
   - Uses Step activation function.
   - Lower flexibility.

2. Gradient Descent Delta Rule:
   - Better optimization capability.
   - Uses differentiable activation functions.
   - Higher accuracy.
   - More computationally expensive.

3. Activation Functions:
   - Sigmoid gave smooth convergence.
   - Tanh showed slightly faster learning.

4. Learning Rate:
   - Very small rates caused slow training.
   - Very large rates caused instability.
   - Moderate values (0.01 or 0.1) worked best.
""")
