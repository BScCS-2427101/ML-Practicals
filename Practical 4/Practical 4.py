# T101 Practical 4: Decision Tree (Entropy-Based like ID3)
# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
# 1. Load the dataset
file_path = r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 4\Iris Dataset.csv"
df = pd.read_csv(file_path)
print("First 5 Records:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nSpecies Distribution:")
print(df['Species'].value_counts())
# 2. Separate features and target variable
X = df.drop(columns=['Id', 'Species'])
y = df['Species']
# 3. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))
# 4. Build an entropy-based Decision Tree
model = DecisionTreeClassifier(
    criterion='entropy',
    random_state=42
)
model.fit(X_train, y_train)
# 5. Make predictions
y_pred = model.predict(X_test)
# 6. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("\n========== MODEL EVALUATION ==========")
print("Training Accuracy:", model.score(X_train, y_train))
print("Testing Accuracy:", accuracy)
print(f"Accuracy Percentage: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
# 7. Calculate entropy manually
def calculate_entropy(labels):
    probabilities = labels.value_counts(normalize=True)
    return -np.sum(probabilities * np.log2(probabilities))
# Identify the root node's feature and threshold
root_index = model.tree_.feature[0]
root_feature = X.columns[root_index]
root_threshold = model.tree_.threshold[0]
# Divide training samples according to the root split
left_mask = X_train[root_feature] <= root_threshold
right_mask = X_train[root_feature] > root_threshold
left_labels = y_train[left_mask]
right_labels = y_train[right_mask]
# Calculate entropy before and after splitting
parent_entropy = calculate_entropy(y_train)
left_entropy = calculate_entropy(left_labels)
right_entropy = calculate_entropy(right_labels)
weighted_entropy = (
    (len(left_labels) / len(y_train)) * left_entropy
    + (len(right_labels) / len(y_train)) * right_entropy
)
# Calculate Information Gain
information_gain = parent_entropy - weighted_entropy
print("\n========== ROOT SPLIT ANALYSIS ==========")
print("Root Feature:", root_feature)
print(f"Root Threshold: {root_threshold:.4f}")
print(f"Parent Entropy: {parent_entropy:.4f}")
print(f"Left Child Entropy: {left_entropy:.4f}")
print(f"Right Child Entropy: {right_entropy:.4f}")
print(f"Weighted Entropy: {weighted_entropy:.4f}")
print(f"Information Gain: {information_gain:.4f}")
print("\nTree Depth:", model.get_depth())
print("Number of Leaf Nodes:", model.get_n_leaves())
# 8. Visualize the Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
).plot(cmap='Blues', ax=ax)

plt.title("Confusion Matrix - Iris Decision Tree")
plt.tight_layout()
plt.show()
# 9. Visualize Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()
plt.figure(figsize=(8, 5))
importance.plot(kind='barh', color='steelblue')
plt.title("Feature Importance - Iris Dataset")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()
# 10. Visualize Information Gain at the Root Node
plt.figure(figsize=(8, 5))
plt.bar(
    ['Parent Entropy', 'Weighted Entropy', 'Information Gain'],
    [parent_entropy, weighted_entropy, information_gain],
    color=['steelblue', 'orange', 'seagreen']
)
plt.title("Entropy and Information Gain at Root Node")
plt.ylabel("Value")
plt.tight_layout()
plt.show()
# 11. Visualize the complete Decision Tree
plt.figure(figsize=(22, 12), dpi=120)
plot_tree(
    model,
    feature_names=X.columns.tolist(),
    class_names=model.classes_.tolist(),
    filled=True,
    rounded=True,
    proportion=False,
    fontsize=9
)
plt.title("Entropy-Based Decision Tree - Iris Classification")
plt.tight_layout()
plt.show()
