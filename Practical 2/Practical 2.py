# T101 Practical 2: KNN for Breast Cancer Medical Diagnosis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree
df = pd.read_csv(r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 2\Breast Cancer Wisconsin (Diagnostic).csv")
print("First Five Records:")
print(df.head())
df = df.drop(columns=["id", "Unnamed: 32"])
df["diagnosis"] = df["diagnosis"].map({
    "M": "Malignant",
    "B": "Benign"
})
print("\nDataset Shape:", df.shape)
print("\nDiagnosis Distribution:")
print(df["diagnosis"].value_counts())
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
metrics = ["euclidean", "manhattan", "chebyshev"]
accuracies = []
models = {}
print("\nAccuracy for Different Distance Metrics:")
for metric in metrics:
    knn = KNeighborsClassifier(
        n_neighbors=5,
        metric=metric
    )
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)
    models[metric] = knn
    print(f"{metric.capitalize()}: {accuracy * 100:.2f}%")
knn = models["euclidean"]
y_pred = knn.predict(X_test_scaled)
print("\nClassification Report (Euclidean Distance):")
print(classification_report(y_test, y_pred))
plt.figure(figsize=(8, 5))
bars = plt.bar(
    [metric.capitalize() for metric in metrics],
    accuracies,
    color=["steelblue", "seagreen", "orange"]
)
for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        accuracy + 0.015,
        f"{accuracy * 100:.2f}%",
        ha="center"
    )
plt.title("KNN Accuracy for Different Distance Metrics")
plt.xlabel("Distance Metric")
plt.ylabel("Accuracy")
plt.ylim(0, 1.1)
plt.tight_layout()
plt.show()
plt.figure(figsize=(7, 5))
df["diagnosis"].value_counts().plot(
    kind="bar",
    color=["seagreen", "indianred"]
)
plt.title("Breast Cancer Diagnosis Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Cases")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, cmap="Blues"
)
plt.title("KNN Confusion Matrix - Breast Cancer")
plt.tight_layout()
plt.show()
dt = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
print(
    "\nDecision Tree Accuracy:",
    f"{accuracy_score(y_test, dt_pred) * 100:.2f}%"
)
plt.figure(figsize=(22, 10))
plot_tree(
    dt,
    feature_names=X.columns.tolist(),
    class_names=dt.classes_.tolist(),
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Decision Tree for Breast Cancer Classification")
plt.tight_layout()
plt.show()
