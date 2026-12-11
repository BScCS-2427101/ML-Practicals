#T101 Practical 9: Bias-Variance Tradeoff using KNN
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
from sklearn.utils import resample
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
# 1. Load the dataset
file_path = r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 9\Iris Dataset.csv"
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

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 4. Define K values
k_values = [1, 5, 30]
model_types = {
    1: 'High Variance',
    5: 'Balanced Model',
    30: 'High Bias'
}

# 5. Define 5-fold Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
results = []
models = {}

# 6. Train and evaluate KNN models
for k in k_values:
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=k,
            metric='euclidean'
        )
    )
    model.fit(X_train, y_train)
    models[k] = model
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    train_accuracy = accuracy_score(
        y_train, y_train_pred
    )
    test_accuracy = accuracy_score(
        y_test, y_test_pred
    )
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring='accuracy'
    )
    print("\n==========================================")
    print(f"K = {k} ({model_types[k]})")
    print("==========================================")
    print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Testing Accuracy : {test_accuracy * 100:.2f}%")
    print(f"Mean CV Accuracy : {cv_scores.mean() * 100:.2f}%")
    print(f"Training Error   : {(1 - train_accuracy) * 100:.2f}%")
    print(f"Testing Error    : {(1 - test_accuracy) * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_test_pred,
        zero_division=0
    ))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    results.append({
        'K Value': k,
        'Model Type': model_types[k],
        'Training Accuracy (%)': train_accuracy * 100,
        'Testing Accuracy (%)': test_accuracy * 100,
        'Mean CV Accuracy (%)': cv_scores.mean() * 100,
        'Training Error (%)': (1 - train_accuracy) * 100,
        'Testing Error (%)': (1 - test_accuracy) * 100
    })

# 7. Display accuracy comparison
comparison = pd.DataFrame(results)
print("\n========== MODEL COMPARISON ==========")
print(comparison.round(2).to_string(index=False))

# 8. Estimate squared bias and variance using bootstrap sampling
# Convert actual test labels into one-hot format
classes = np.sort(y_train.unique())
actual_labels = (
    y_test.to_numpy()[:, None] == classes[None, :]
).astype(float)
bias_values = []
variance_values = []
n_bootstraps = 50
print("\n========== BIAS-VARIANCE ANALYSIS ==========")
for k in k_values:
    probability_predictions = []
    for i in range(n_bootstraps):
        # Generate a bootstrap sample of training data
        X_bootstrap, y_bootstrap = resample(
            X_train,
            y_train,
            replace=True,
            random_state=i,
            stratify=y_train
        )
        bootstrap_model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=k,
                metric='euclidean'
            )
        )
        bootstrap_model.fit(
            X_bootstrap, y_bootstrap
        )
        probabilities = bootstrap_model.predict_proba(
            X_test
        )
        probability_predictions.append(probabilities)
    probability_predictions = np.array(
        probability_predictions
    )
    # Calculate average predicted probabilities
    mean_predictions = probability_predictions.mean(axis=0)
    # Estimate squared bias using observed test labels
    bias_squared = np.mean(
        np.sum(
            (mean_predictions - actual_labels) ** 2,
            axis=1
        )
    )
    # Calculate prediction variance
    variance = np.mean(
        np.sum(
            (probability_predictions - mean_predictions) ** 2,
            axis=2
        )
    )
    bias_values.append(bias_squared)
    variance_values.append(variance)
    print(f"\nK = {k} ({model_types[k]})")
    print(f"Estimated Squared Bias: {bias_squared:.4f}")
    print(f"Estimated Variance    : {variance:.4f}")
    print(f"Total Squared Error   : {bias_squared + variance:.4f}")

# 9. Display bias-variance comparison
bias_variance_table = pd.DataFrame({
    'K Value': k_values,
    'Estimated Squared Bias': bias_values,
    'Estimated Variance': variance_values,
    'Total Squared Error': (
        np.array(bias_values) + np.array(variance_values)
    )
})
print("\n========== BIAS-VARIANCE COMPARISON ==========")
print(
    bias_variance_table.round(4).to_string(index=False)
)

# 10. Plot training and testing accuracy comparison
x = np.arange(len(k_values))
width = 0.35
plt.figure(figsize=(10, 6))
train_bars = plt.bar(
    x - width / 2,
    comparison['Training Accuracy (%)'],
    width,
    label='Training Accuracy',
    color='steelblue'
)
test_bars = plt.bar(
    x + width / 2,
    comparison['Testing Accuracy (%)'],
    width,
    label='Testing Accuracy',
    color='orange'
)
for bars in [train_bars, test_bars]:
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f'{height:.2f}%',
            ha='center'
        )
plt.xticks(
    x,
    ['K=1 (High Variance)',
     'K=5 (Balanced)',
     'K=30 (High Bias)']
)
plt.xlabel("KNN Models")
plt.ylabel("Accuracy (%)")
plt.title("Training vs Testing Accuracy - KNN")
plt.ylim(0, 110)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# 11. Plot training, testing and CV error for K=1 to K=30
all_k_values = range(1, 31)
train_errors = []
test_errors = []
cv_errors = []
for k in all_k_values:
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )
    model.fit(X_train, y_train)
    train_errors.append(
        1 - model.score(X_train, y_train)
    )
    test_errors.append(
        1 - model.score(X_test, y_test)
    )
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring='accuracy'
    )
    cv_errors.append(
        1 - scores.mean()
    )
plt.figure(figsize=(11, 6))
plt.plot(
    all_k_values,
    np.array(train_errors) * 100,
    marker='o',
    label='Training Error',
    color='blue'
)
plt.plot(
    all_k_values,
    np.array(test_errors) * 100,
    marker='s',
    label='Testing Error',
    color='red'
)
plt.plot(
    all_k_values,
    np.array(cv_errors) * 100,
    linestyle='--',
    label='Cross-Validation Error',
    color='green'
)
plt.axvline(
    x=1,
    color='purple',
    linestyle=':',
    label='High Variance (K=1)'
)
plt.axvline(
    x=30,
    color='orange',
    linestyle=':',
    label='High Bias (K=30)'
)
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Error Rate (%)")
plt.title("Effect of K on KNN Model Error")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 12. Plot estimated bias and variance
plt.figure(figsize=(9, 6))
plt.plot(
    k_values,
    bias_values,
    marker='o',
    linewidth=2,
    color='red',
    label='Estimated Squared Bias'
)
plt.plot(
    k_values,
    variance_values,
    marker='s',
    linewidth=2,
    color='blue',
    label='Estimated Variance'
)
plt.plot(
    k_values,
    np.array(bias_values) + np.array(variance_values),
    marker='^',
    linestyle='--',
    color='green',
    label='Total Squared Error'
)
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Estimated Error")
plt.title("Bias-Variance Tradeoff - KNN")
plt.xticks(k_values)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 13. Visualize confusion matrices
for k, model in models.items():
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    ).plot(cmap='Blues', ax=ax)
    plt.title(
        f"Confusion Matrix - K={k} ({model_types[k]})"
    )
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()

# 14. Visualize KNN decision boundaries
# Use two petal features for 2D visualization
X_train_2d = X_train[
    ['PetalLengthCm', 'PetalWidthCm']
]
X_test_2d = X_test[
    ['PetalLengthCm', 'PetalWidthCm']
]

# Encode species into numerical values
class_mapping = {
    name: i for i, name in enumerate(classes)
}
y_train_encoded = y_train.map(class_mapping)
y_test_encoded = y_test.map(class_mapping)

# Create a mesh grid
x_min = X['PetalLengthCm'].min() - 0.5
x_max = X['PetalLengthCm'].max() + 0.5

y_min = X['PetalWidthCm'].min() - 0.5
y_max = X['PetalWidthCm'].max() + 0.5
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 250),
    np.linspace(y_min, y_max, 250)
)
grid_points = pd.DataFrame({
    'PetalLengthCm': xx.ravel(),
    'PetalWidthCm': yy.ravel()
})

# Plot decision boundaries for each K
for k in k_values:
    model_2d = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )
    model_2d.fit(X_train_2d, y_train_encoded)
    Z = model_2d.predict(grid_points)
    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(8, 6))
    plt.contourf(
        xx, yy, Z,
        alpha=0.25,
        cmap='viridis',
        levels=[-0.5, 0.5, 1.5, 2.5]
    )
    colors = ['purple', 'teal', 'goldenrod']
    for i, species in enumerate(classes):
        mask = y_train_encoded == i
        plt.scatter(
            X_train_2d.loc[mask, 'PetalLengthCm'],
            X_train_2d.loc[mask, 'PetalWidthCm'],
            color=colors[i],
            edgecolor='black',
            label=species
        )
    plt.xlabel("Petal Length (cm)")
    plt.ylabel("Petal Width (cm)")
    plt.title(
        f"KNN Decision Boundary - K={k} ({model_types[k]})"
    )
    plt.legend()
    plt.tight_layout()
    plt.show()

# 15. Train an additional Decision Tree for visualization
tree_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=4,
    random_state=42
)
tree_model.fit(X_train, y_train)
print("\n========== ADDITIONAL DECISION TREE ==========")
print(
    f"Decision Tree Accuracy: "
    f"{tree_model.score(X_test, y_test) * 100:.2f}%"
)

# 16. Visualize Decision Tree
plt.figure(figsize=(24, 12), dpi=120)
plot_tree(
    tree_model,
    feature_names=X.columns.tolist(),
    class_names=tree_model.classes_.tolist(),
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Decision Tree - Iris Species Classification")
plt.tight_layout()
plt.show()
