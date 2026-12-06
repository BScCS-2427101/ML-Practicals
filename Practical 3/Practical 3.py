# T101 Practical 3: KNN for Handwritten Digit Recognition
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree
digits = load_digits()
X = digits.data
y = digits.target
print("Sklearn Digits Dataset Shape:", X.shape)
print("Digit Classes:", np.unique(y))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
knn = KNeighborsClassifier(
    n_neighbors=5,
    metric="euclidean"
)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
knn_accuracy = accuracy_score(y_test, y_pred)
print("\nKNN Accuracy:", f"{knn_accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
plt.figure(figsize=(12, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(
        digits.images[i],
        cmap="gray_r"
    )
    plt.title(f"Digit: {digits.target[i]}")
    plt.axis("off")
plt.suptitle("Sample Handwritten Digits")
plt.tight_layout()
plt.show()
distances, indices = knn.kneighbors(
    X_test[:3],
    n_neighbors=5
)
fig, axes = plt.subplots(3, 6, figsize=(13, 7))
for i in range(3):
    axes[i, 0].imshow(
        X_test[i].reshape(8, 8),
        cmap="gray_r"
    )
    axes[i, 0].set_title(
        f"Test Image {i + 1}\n"
        f"Actual: {y_test[i]}\n"
        f"Predicted: {y_pred[i]}"
    )
    axes[i, 0].axis("off")
    for j in range(5):
        index = indices[i, j]
        axes[i, j + 1].imshow(
            X_train[index].reshape(8, 8),
            cmap="gray_r"
        )
        axes[i, j + 1].set_title(
            f"Neighbor {j + 1}\n"
            f"Digit: {y_train[index]}\n"
            f"Dist: {distances[i, j]:.2f}"
        )
        axes[i, j + 1].axis("off")
plt.suptitle("Five Nearest Neighbors for Three Test Images")
plt.tight_layout()
plt.show()
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, cmap="Blues"
)
plt.title("KNN Confusion Matrix - Digit Recognition")
plt.tight_layout()
plt.show()
dt = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)
print(
    "\nDecision Tree Accuracy:",
    f"{dt_accuracy * 100:.2f}%"
)
plt.figure(figsize=(7, 5))
bars = plt.bar(
    ["KNN", "Decision Tree"],
    [knn_accuracy, dt_accuracy],
    color=["steelblue", "orange"]
)
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.02,
        f"{height * 100:.2f}%",
        ha="center"
    )
plt.title("KNN vs Decision Tree Accuracy")
plt.ylabel("Accuracy")
plt.ylim(0, 1.1)
plt.tight_layout()
plt.show()
plt.figure(figsize=(30, 14))
plot_tree(
    dt,
    feature_names=[f"Pixel {i}" for i in range(64)],
    class_names=[str(i) for i in dt.classes_],
    filled=True,
    rounded=True,
    fontsize=7
)
plt.title("Decision Tree for Handwritten Digit Recognition")
plt.tight_layout()
plt.show()
df = pd.read_csv(
    r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 3\Handwritten Digit Recognition.csv",
    nrows=3
)
csv_pixels = df.to_numpy()
processed_images = []
for pixels in csv_pixels:
    image = Image.fromarray(
        pixels.reshape(28, 28).astype(np.uint8)
    )
    resized_image = image.resize(
        (8, 8), Image.Resampling.BOX
    )
    processed = np.array(
        resized_image, dtype=float
    ) / 255 * 16
    processed_images.append(processed.flatten())
processed_images = np.array(processed_images)
csv_predictions = knn.predict(processed_images)
print("\nPredictions for Uploaded CSV Images:")
plt.figure(figsize=(10, 4))
for i in range(3):
    print(f"Image {i + 1}: Digit {csv_predictions[i]}")
    plt.subplot(1, 3, i + 1)
    plt.imshow(
        csv_pixels[i].reshape(28, 28),
        cmap="gray_r"
    )
    plt.title(f"Predicted Digit: {csv_predictions[i]}")
    plt.axis("off")
plt.suptitle("Handwritten Digit Predictions from CSV")
plt.tight_layout()
plt.show()
