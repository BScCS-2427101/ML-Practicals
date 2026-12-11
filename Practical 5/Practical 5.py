# T101 Practical 5: Decision Tree for Titanic Survival Prediction
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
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
file_path = r"C:\Users\rajde\OneDrive\Rajdeep's File\Machine Learning\Practical 5\Titanic-Dataset.csv"
df = pd.read_csv(file_path)
print("First 5 Records:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values Before Preprocessing:")
print(df.isnull().sum())
print("\nSurvival Distribution:")
print(df['Survived'].value_counts())

# 2. Remove unnecessary columns
df = df.drop(columns=[
    'PassengerId', 'Name', 'Ticket', 'Cabin'
])

# 3. Separate features and target variable
X = df.drop(columns=['Survived'])
y = df['Survived']

# Identify numerical and categorical features
numerical_features = [
    'Pclass', 'Age', 'SibSp', 'Parch', 'Fare'
]
categorical_features = ['Sex', 'Embarked']

# 4. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 5. Handle missing values and categorical features
# Replace missing numerical values using the median
numerical_transformer = SimpleImputer(
    strategy='median'
)

# Replace missing categorical values using the mode
# Convert categorical values using One-Hot Encoding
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

# Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()
print("\nProcessed Feature Names:")
print(feature_names)
print("\nPreprocessing Completed Successfully.")

# 6. Build the Decision Tree model
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=4,
    random_state=42
)
model.fit(X_train_processed, y_train)

# 7. Make predictions
y_pred = model.predict(X_test_processed)

# 8. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("\n========== MODEL EVALUATION ==========")
print("Training Accuracy:",
      model.score(X_train_processed, y_train))
print("Testing Accuracy:", accuracy)
print(f"Accuracy Percentage: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=['Not Survived', 'Survived']
))
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print("\nTree Depth:", model.get_depth())
print("Number of Leaf Nodes:", model.get_n_leaves())

# 9. Display actual and predicted survival results
results = pd.DataFrame({
    'Actual Survival': y_test.values,
    'Predicted Survival': y_pred
})
print("\nFirst 10 Predictions:")
print(results.head(10))

# 10. Visualize Survival Distribution
survival_counts = df['Survived'].value_counts().sort_index()
plt.figure(figsize=(7, 5))
plt.bar(
    ['Not Survived', 'Survived'],
    survival_counts.values,
    color=['indianred', 'seagreen']
)
plt.title("Passenger Survival Distribution")
plt.xlabel("Survival Status")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.show()

# 11. Visualize the Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Not Survived', 'Survived']
).plot(cmap='Blues', ax=ax)
plt.title("Confusion Matrix - Titanic Decision Tree")
plt.tight_layout()
plt.show()

# 12. Visualize Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=feature_names
).sort_values()
plt.figure(figsize=(9, 6))
importance.plot(
    kind='barh',
    color='steelblue'
)
plt.title("Feature Importance - Titanic Dataset")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# 13. Visualize the complete Decision Tree
plt.figure(figsize=(26, 13), dpi=120)
plot_tree(
    model,
    feature_names=feature_names.tolist(),
    class_names=['Not Survived', 'Survived'],
    filled=True,
    rounded=True,
    proportion=False,
    fontsize=9
)
plt.title("Decision Tree - Titanic Survival Prediction")
plt.tight_layout()
plt.show()
