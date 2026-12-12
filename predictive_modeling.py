
# PREDICTIVE MODELING USING MACHINE LEARNING
# Algorithm: Random Forest Classifier
# Dataset: Titanic Passenger Dataset

import os
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    ConfusionMatrixDisplay
)

# 1. Create output folder
OUTPUT_DIR = "predictive_modeling_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("PREDICTIVE MODELING PROJECT")
print("-" * 45)

# 2. Load dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
dataset_path = os.path.join(OUTPUT_DIR, "titanic_dataset.csv")

print("\nDownloading Titanic dataset...")
urllib.request.urlretrieve(url, dataset_path)

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

# 3. Select useful features and target
features = [
    "pclass", "sex", "age", "sibsp",
    "parch", "fare", "embarked", "alone"
]

X = df[features]
y = df["survived"]

# 4. Identify numerical and categorical columns
numeric_features = [
    "pclass", "age", "sibsp", "parch", "fare"
]

categorical_features = [
    "sex", "embarked", "alone"
]

# 5. Preprocess the data
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 6. Create the Random Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# 7. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 8. Train the model
print("\nTraining the Random Forest model...")
model.fit(X_train, y_train)
print("Model training completed!")

# 9. Make predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 10. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\nMODEL PERFORMANCE")
print("-" * 45)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

# 11. Generate classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=["Did Not Survive", "Survived"],
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

# 12. Create and save confusion matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Did Not Survive", "Survived"]
)

display.plot(cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png")
)
plt.show()
plt.close()

# 13. Create and save ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_probability)

plt.figure(figsize=(7, 5))
plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.3f})"
)
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"))
plt.show()
plt.close()

# 14. Save evaluation metrics
metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    "Score": [accuracy, precision, recall, f1, roc_auc]
})

metrics.to_csv(
    os.path.join(OUTPUT_DIR, "model_evaluation_metrics.csv"),
    index=False
)

# 15. Save classification report
with open(
    os.path.join(OUTPUT_DIR, "model_evaluation_report.txt"),
    "w"
) as file:
    file.write("PREDICTIVE MODELING USING MACHINE LEARNING\n")
    file.write("=" * 50 + "\n")
    file.write("Dataset: Titanic Passenger Dataset\n")
    file.write("Algorithm: Random Forest Classifier\n")
    file.write("Training/Test Split: 80% / 20%\n\n")
    file.write("MODEL PERFORMANCE\n")
    file.write(metrics.to_string(index=False))
    file.write("\n\nCLASSIFICATION REPORT\n")
    file.write(report)
    file.write("\n\nCONFUSION MATRIX\n")
    file.write(str(cm))

# 16. Final interpretation
print("\nPROJECT INTERPRETATION")
print("-" * 45)
print(
    f"The Random Forest model achieved an accuracy of "
    f"{accuracy * 100:.2f}% on the test dataset."
)
print(
    f"The ROC-AUC score was {roc_auc:.4f}, "
    "indicating the model's ability to distinguish between "
    "survivors and non-survivors."
)
print(
    "The confusion matrix and ROC curve provide visual "
    "information about the model's performance."
)

print("\nAll project outputs saved in:", OUTPUT_DIR)
print("\nPROJECT COMPLETED SUCCESSFULLY!")
