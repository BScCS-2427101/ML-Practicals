#T101 Practical 8: Overfitting and Underfitting Demonstration
# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# 1. Load the dataset
file_path = r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 8\Titanic-Dataset.csv"
df = pd.read_csv(file_path)
print("First 5 Records:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values Before Preprocessing:")
print(df.isnull().sum())

# 2. Remove unnecessary columns
df = df.drop(columns=[
    'PassengerId', 'Name', 'Ticket', 'Cabin'
])

# 3. Separate features and target variable
X = df.drop(columns=['Survived'])
y = df['Survived']
numerical_features = [
    'Pclass', 'Age', 'SibSp', 'Parch', 'Fare'
]
categorical_features = [
    'Sex', 'Embarked'
]

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 5. Handle missing values and categorical features
numerical_transformer = SimpleImputer(
    strategy='median'
)
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    verbose_feature_names_out=False
)

# 6. Create a function to build Decision Tree models
def build_model(depth=None):
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('tree', DecisionTreeClassifier(
            criterion='gini',
            max_depth=depth,
            random_state=42
        ))
    ])

# 7. Find the optimal tree depth using Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
parameter_grid = {
    'tree__max_depth': list(range(1, 21))
}
grid_search = GridSearchCV(
    estimator=build_model(),
    param_grid=parameter_grid,
    cv=cv,
    scoring='accuracy',
    return_train_score=True
)
grid_search.fit(X_train, y_train)
optimal_depth = grid_search.best_params_['tree__max_depth']
print("\n========== CROSS-VALIDATION RESULTS ==========")
print("Optimal Tree Depth:", optimal_depth)
print(
    f"Best CV Accuracy: "
    f"{grid_search.best_score_ * 100:.2f}%"
)

# 8. Create the three Decision Tree models
models = {
    'Underfitting (Depth=1)': build_model(1),
    'Overfitting (Depth=10)': build_model(10),
    f'Optimal (Depth={optimal_depth})': grid_search.best_estimator_
}
results = []

# 9. Train and evaluate all three models
for name, model in models.items():
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    train_accuracy = accuracy_score(
        y_train, y_train_pred
    )
    test_accuracy = accuracy_score(
        y_test, y_test_pred
    )
    accuracy_gap = train_accuracy - test_accuracy
    tree = model.named_steps['tree']
    print("\n==========================================")
    print(name)
    print("==========================================")
    print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Testing Accuracy : {test_accuracy * 100:.2f}%")
    print(f"Accuracy Gap     : {accuracy_gap * 100:.2f}%")
    print("Tree Depth:", tree.get_depth())
    print("Number of Leaf Nodes:", tree.get_n_leaves())
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_test_pred,
        target_names=['Not Survived', 'Survived'],
        zero_division=0
    ))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    results.append({
        'Model': name,
        'Depth': tree.get_depth(),
        'Training Accuracy (%)': train_accuracy * 100,
        'Testing Accuracy (%)': test_accuracy * 100,
        'Accuracy Gap (%)': accuracy_gap * 100
    })

# 10. Display model comparison
comparison = pd.DataFrame(results)
print("\n========== MODEL COMPARISON ==========")
print(
    comparison.round(2).to_string(index=False)
)

# 11. Plot training and testing accuracy comparison
x = np.arange(len(comparison))
width = 0.35
plt.figure(figsize=(11, 6))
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
plt.xticks(x, comparison['Model'])
plt.xlabel("Decision Tree Models")
plt.ylabel("Accuracy (%)")
plt.title("Underfitting vs Overfitting vs Optimal Model")
plt.ylim(0, 110)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# 12. Plot training and testing accuracy for different depths
depths = range(1, 21)
train_scores = []
test_scores = []
for depth in depths:

    model = build_model(depth)
    model.fit(X_train, y_train)

    train_scores.append(
        model.score(X_train, y_train)
    )

    test_scores.append(
        model.score(X_test, y_test)
    )

cv_scores = grid_search.cv_results_['mean_test_score']
plt.figure(figsize=(11, 6))
plt.plot(
    depths,
    np.array(train_scores) * 100,
    marker='o',
    label='Training Accuracy',
    color='blue'
)
plt.plot(
    depths,
    np.array(test_scores) * 100,
    marker='s',
    label='Testing Accuracy',
    color='orange'
)
plt.plot(
    depths,
    cv_scores * 100,
    marker='^',
    linestyle='--',
    label='Cross-Validation Accuracy',
    color='green'
)
plt.axvline(
    optimal_depth,
    color='red',
    linestyle='--',
    label=f'Optimal Depth = {optimal_depth}'
)
plt.title("Effect of Tree Depth on Model Generalization")
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy (%)")
plt.xticks(list(depths))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 13. Plot confusion matrices for all three models
for name, model in models.items():
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Not Survived', 'Survived']
    ).plot(cmap='Blues', ax=ax)
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.show()

# 14. Visualize all three Decision Trees
for name, model in models.items():
    tree = model.named_steps['tree']
    feature_names = model.named_steps[
        'preprocessor'
    ].get_feature_names_out()

    # Adjust figure size according to tree depth
    if tree.get_depth() > 6:
        figure_size = (50, 22)
        font_size = 6
    else:
        figure_size = (24, 12)
        font_size = 9
    plt.figure(figsize=figure_size, dpi=120)
    plot_tree(
        tree,
        feature_names=feature_names.tolist(),
        class_names=['Not Survived', 'Survived'],
        filled=True,
        rounded=True,
        fontsize=font_size
    )
    plt.title(f"Decision Tree - {name}")
    plt.tight_layout()
    plt.show()
