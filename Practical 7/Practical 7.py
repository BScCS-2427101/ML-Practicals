#T101 Practical 7: Classification Metrics and Cross-Validation
# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load the dataset
file_path = r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 7\Breast Cancer Wisconsin (Diagnostic).csv"
df = pd.read_csv(file_path)
print("First 5 Records:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Data preprocessing
# Remove unnecessary and empty columns
df = df.drop(columns=['id', 'Unnamed: 32'])

# Encode the target variable
# Benign = 0, Malignant = 1
df['diagnosis'] = df['diagnosis'].map({
    'B': 0,
    'M': 1
})
print("\nDiagnosis Distribution:")
print(df['diagnosis'].value_counts())

# 3. Separate features and target variable
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 5. Build the KNN model with feature scaling
knn_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(
        n_neighbors=5,
        metric='euclidean'
    )
)

# 6. Train the model
knn_model.fit(X_train, y_train)

# 7. Make predictions
y_pred = knn_model.predict(X_test)

# Probability of malignant diagnosis
y_prob = knn_model.predict_proba(X_test)[:, 1]

# 8. Calculate classification metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
print("\n========== CLASSIFICATION METRICS ==========")
print(f"Accuracy          : {accuracy:.4f}")
print(f"Precision         : {precision:.4f}")
print(f"Recall/Sensitivity: {recall:.4f}")
print(f"F1-Score          : {f1:.4f}")
print(f"ROC-AUC Score     : {roc_auc:.4f}")
print(f"\nAccuracy Percentage: {accuracy * 100:.2f}%")

# 9. Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=['Benign', 'Malignant']
))

# 10. Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp)
print("\nTrue Positive :", tp)
print("True Negative :", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print(f"\nSpecificity: {specificity:.4f}")

# 11. Perform 5-fold Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
cv_scores = cross_val_score(
    knn_model,
    X_train,
    y_train,
    cv=cv,
    scoring='accuracy'
)
print("\n========== 5-FOLD CROSS-VALIDATION ==========")
for i, score in enumerate(cv_scores, start=1):
    print(f"Fold {i} Accuracy: {score * 100:.2f}%")
print(f"\nMean CV Accuracy: {cv_scores.mean() * 100:.2f}%")
print(
    f"Standard Deviation: {cv_scores.std() * 100:.2f}%"
)

# 12. Visualize Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Benign', 'Malignant']
).plot(cmap='Blues', ax=ax)

plt.title("Confusion Matrix - KNN Breast Cancer")
plt.tight_layout()
plt.show()

# 13. Visualize Classification Metrics
metrics = [
    'Accuracy', 'Precision', 'Recall',
    'F1-Score', 'ROC-AUC', 'Specificity'
]
scores = [
    accuracy, precision, recall,
    f1, roc_auc, specificity
]
plt.figure(figsize=(10, 6))
bars = plt.bar(
    metrics,
    np.array(scores) * 100,
    color=[
        'steelblue', 'seagreen', 'orange',
        'purple', 'teal', 'slategray'
    ]
)
for bar, score in zip(bars, scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score * 100 + 1,
        f'{score * 100:.2f}%',
        ha='center'
    )
plt.title("Classification Metrics - KNN")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.tight_layout()
plt.show()

# 14. Plot ROC-AUC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(
    fpr, tpr,
    color='darkorange',
    linewidth=2,
    label=f'KNN (AUC = {roc_auc:.4f})'
)
plt.plot(
    [0, 1], [0, 1],
    linestyle='--',
    color='gray',
    label='Random Classifier'
)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.title("ROC Curve - Breast Cancer Classification")
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 15. Visualize 5-fold Cross-Validation
folds = np.arange(1, 6)
plt.figure(figsize=(8, 5))

bars = plt.bar(
    folds,
    cv_scores * 100,
    color='steelblue'
)
for bar, score in zip(bars, cv_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score * 100 + 1,
        f'{score * 100:.2f}%',
        ha='center'
    )
plt.axhline(
    cv_scores.mean() * 100,
    color='red',
    linestyle='--',
    label=f'Mean = {cv_scores.mean() * 100:.2f}%'
)
plt.title("5-Fold Cross-Validation Accuracy")
plt.xlabel("Fold Number")
plt.ylabel("Accuracy (%)")
plt.xticks(folds)
plt.ylim(0, 110)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# 16. Train an additional Decision Tree for visualization
tree_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=42
)
tree_model.fit(X_train, y_train)
print("\n========== ADDITIONAL DECISION TREE ==========")
print(
    f"Decision Tree Accuracy: "
    f"{tree_model.score(X_test, y_test) * 100:.2f}%"
)

# 17. Visualize Decision Tree
plt.figure(figsize=(24, 12), dpi=120)
plot_tree(
    tree_model,
    feature_names=X.columns.tolist(),
    class_names=['Benign', 'Malignant'],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Decision Tree - Breast Cancer Classification")
plt.tight_layout()
plt.show()
