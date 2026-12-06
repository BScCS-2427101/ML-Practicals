# T101 Practical 1: KNN for Botanical Species Identification
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree
df = pd.read_csv(r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 1\Iris Dataset.csv")
print("First Five Records:")
print(df.head())
print("\nDataset Shape:", df.shape)
X = df.drop(columns=["Id", "Species"])
y = df["Species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
k_values = [3, 5, 7]
accuracies = []
models = {}
print("\nKNN Accuracy Comparison:")
for k in k_values:
    knn = KNeighborsClassifier(
        n_neighbors=k, metric="euclidean"
    )
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)
    models[k] = knn
    print(f"K = {k}: Accuracy = {accuracy * 100:.2f}%")
train_data = X_train.to_numpy()
test_data = X_test.to_numpy()
train_labels = y_train.to_numpy()
print("\nManual Euclidean Distance Calculation")
print("For First Five Test Samples:")
for i in range(5):
    distances = []
    print(f"\nTest Sample {i + 1}: {test_data[i]}")
    print("Actual Species:", y_test.iloc[i])
    for j in range(len(train_data)):
        squared_sum = 0
        for f in range(train_data.shape[1]):
            squared_sum += (
                test_data[i][f] - train_data[j][f]
            ) ** 2
        distance = np.sqrt(squared_sum)
        distances.append(distance)
    nearest = np.argsort(distances)[:7]
    print("Seven Nearest Neighbors:")
    for rank, index in enumerate(nearest, start=1):
        print(
            f"Neighbor {rank}: "
            f"Distance = {distances[index]:.4f}, "
            f"Species = {train_labels[index]}"
        )
    index = nearest[0]
    terms = [
        f"({test_data[i][f]} - {train_data[index][f]})^2"
        for f in range(train_data.shape[1])
    ]
    print("Nearest Neighbor Calculation:")
    print(
        "sqrt(" + " + ".join(terms) + ")",
        f"= {distances[index]:.4f}"
    )
knn = models[5]
y_pred = knn.predict(X_test)

print("\nClassification Report (K = 5):")
print(classification_report(y_test, y_pred))
plt.figure(figsize=(7, 5))
plt.plot(
    k_values, accuracies,
    marker="o", color="blue", linewidth=2
)
plt.title("KNN Accuracy for Different K Values")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.xticks(k_values)
plt.ylim(0, 1.05)
plt.grid(True)
plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 5))
for species in y.unique():
    subset = df[df["Species"] == species]
    plt.scatter(
        subset["PetalLengthCm"],
        subset["PetalWidthCm"],
        label=species
    )
plt.title("Iris Flower Species Classification")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, cmap="Blues"
)
plt.title("KNN Confusion Matrix (K = 5)")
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
plt.figure(figsize=(18, 9))
plot_tree(
    dt,
    feature_names=X.columns.tolist(),
    class_names=dt.classes_.tolist(),
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree for Iris Species Classification")
plt.tight_layout()
plt.show()
