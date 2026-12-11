# T101 Practical 6: Decision Tree for Heart Disease Diagnosis
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# 1. Load the dataset
file_path = r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 6\synthetic_heart_disease_dataset.csv"

# Preserve 'None' as a valid alcohol intake category
df = pd.read_csv(file_path, keep_default_na=False)
print("First 5 Records:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nHeart Disease Distribution:")
print(df['Heart_Disease'].value_counts())

# 2. Separate features and target variable
X = df.drop(columns=['Heart_Disease'])
y = df['Heart_Disease']

# Identify numerical and categorical features
numerical_features = X.select_dtypes(
    include=['number']
).columns.tolist()
categorical_features = X.select_dtypes(
    include=['object', 'string']
).columns.tolist()
print("\nNumerical Features:")
print(numerical_features)
print("\nCategorical Features:")
print(categorical_features)

# 3. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 4. Preprocess numerical and categorical features
preprocessor = ColumnTransformer(
    transformers=[
        (
            'num',
            SimpleImputer(strategy='median'),
            numerical_features
        ),
        (
            'cat',
            OneHotEncoder(handle_unknown='ignore'),
            categorical_features
        )
    ],
    verbose_feature_names_out=False
)
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()
print("\nPreprocessing Completed Successfully.")

# 5. Build Decision Tree models using Gini and Entropy
gini_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=4,
    random_state=42
)
entropy_model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=4,
    random_state=42
)

# 6. Train both models
gini_model.fit(X_train_processed, y_train)
entropy_model.fit(X_train_processed, y_train)

# 7. Make predictions
gini_pred = gini_model.predict(X_test_processed)
entropy_pred = entropy_model.predict(X_test_processed)

# 8. Calculate accuracy
gini_accuracy = accuracy_score(y_test, gini_pred)
entropy_accuracy = accuracy_score(y_test, entropy_pred)
gini_train_accuracy = gini_model.score(
    X_train_processed, y_train
)
entropy_train_accuracy = entropy_model.score(
    X_train_processed, y_train
)

# 9. Evaluate the Gini model
print("\n========== GINI MODEL EVALUATION ==========")
print(f"Training Accuracy: {gini_train_accuracy * 100:.2f}%")
print(f"Testing Accuracy: {gini_accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(
    y_test, gini_pred,
    target_names=['No Heart Disease', 'Heart Disease']
))
gini_cm = confusion_matrix(y_test, gini_pred)
print("\nConfusion Matrix:")
print(gini_cm)
print("\nTree Depth:", gini_model.get_depth())
print("Number of Leaf Nodes:", gini_model.get_n_leaves())

# 10. Evaluate the Entropy model
print("\n========== ENTROPY MODEL EVALUATION ==========")
print(f"Training Accuracy: {entropy_train_accuracy * 100:.2f}%")
print(f"Testing Accuracy: {entropy_accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(
    y_test, entropy_pred,
    target_names=['No Heart Disease', 'Heart Disease']
))
entropy_cm = confusion_matrix(y_test, entropy_pred)
print("\nConfusion Matrix:")
print(entropy_cm)
print("\nTree Depth:", entropy_model.get_depth())
print("Number of Leaf Nodes:", entropy_model.get_n_leaves())

# 11. Compare both models
comparison = pd.DataFrame({
    'Criterion': ['Gini', 'Entropy'],
    'Training Accuracy (%)': [
        gini_train_accuracy * 100,
        entropy_train_accuracy * 100
    ],
    'Testing Accuracy (%)': [
        gini_accuracy * 100,
        entropy_accuracy * 100
    ],
    'Tree Depth': [
        gini_model.get_depth(),
        entropy_model.get_depth()
    ],
    'Leaf Nodes': [
        gini_model.get_n_leaves(),
        entropy_model.get_n_leaves()
    ]
})
print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# Identify the better-performing model
if np.isclose(gini_accuracy, entropy_accuracy):
    print("\nBoth models achieved the same testing accuracy.")
elif gini_accuracy > entropy_accuracy:
    print("\nGini performed better than Entropy.")
else:
    print("\nEntropy performed better than Gini.")

# 12. Visualize Heart Disease Distribution
disease_counts = y.value_counts().sort_index()
plt.figure(figsize=(7, 5))
plt.bar(
    ['No Heart Disease', 'Heart Disease'],
    disease_counts.values,
    color=['seagreen', 'indianred']
)
plt.title("Heart Disease Distribution")
plt.xlabel("Disease Status")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# 13. Visualize Gini Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay(
    confusion_matrix=gini_cm,
    display_labels=['No Disease', 'Disease']
).plot(cmap='Blues', ax=ax)
plt.title("Confusion Matrix - Gini Decision Tree")
plt.tight_layout()
plt.show()

# 14. Visualize Entropy Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay(
    confusion_matrix=entropy_cm,
    display_labels=['No Disease', 'Disease']
).plot(cmap='Greens', ax=ax)

plt.title("Confusion Matrix - Entropy Decision Tree")
plt.tight_layout()
plt.show()

# 15. Visualize Gini vs Entropy Accuracy
plt.figure(figsize=(7, 5))
accuracy_values = [
    gini_accuracy * 100,
    entropy_accuracy * 100
]
bars = plt.bar(
    ['Gini', 'Entropy'],
    accuracy_values,
    color=['steelblue', 'seagreen']
)
for bar, value in zip(bars, accuracy_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f'{value:.2f}%',
        ha='center'
    )
plt.title("Accuracy Comparison - Gini vs Entropy")
plt.xlabel("Splitting Criterion")
plt.ylabel("Testing Accuracy (%)")
plt.ylim(0, 105)
plt.tight_layout()
plt.show()

# 16. Visualize Feature Importance Comparison
importance = pd.DataFrame({
    'Gini': gini_model.feature_importances_,
    'Entropy': entropy_model.feature_importances_
}, index=feature_names)

# Select the 10 most important features
top_features = importance.sum(axis=1).nlargest(10).index
importance.loc[top_features].iloc[::-1].plot(
    kind='barh',
    figsize=(10, 6),
    color=['steelblue', 'seagreen']
)
plt.title("Feature Importance - Gini vs Entropy")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# 17. Visualize the complete Gini Decision Tree
plt.figure(figsize=(26, 14), dpi=120)
plot_tree(
    gini_model,
    feature_names=feature_names.tolist(),
    class_names=['No Disease', 'Heart Disease'],
    filled=True,
    rounded=True,
    proportion=False,
    fontsize=9
)
plt.title("Gini-Based Decision Tree - Heart Disease")
plt.tight_layout()
plt.show()

# 18. Visualize the complete Entropy Decision Tree
plt.figure(figsize=(26, 14), dpi=120)
plot_tree(
    entropy_model,
    feature_names=feature_names.tolist(),
    class_names=['No Disease', 'Heart Disease'],
    filled=True,
    rounded=True,
    proportion=False,
    fontsize=9
)
plt.title("Entropy-Based Decision Tree - Heart Disease")
plt.tight_layout()
plt.show()
