import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.preprocessing import LabelEncoder


# =========================
# 1. Load the 3 CSV files
# =========================

csv_files = {
    "0% stenosis": "mova_features_sin.csv",
    "50% stenosis": "mova_features50.csv",
    "80% stenosis": "mova_features80.csv"
}

dataframes = []

for condition, path in csv_files.items():
    df_temp = pd.read_csv(path)
    df_temp.columns = df_temp.columns.str.strip()

    # Create/overwrite condition label
    df_temp["condicion"] = condition

    dataframes.append(df_temp)

df = pd.concat(dataframes, ignore_index=True)

print("Combined dataset loaded successfully.")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nClass counts:")
print(df["condicion"].value_counts())


# =========================
# 2. Basic cleaning
# =========================

df = df.dropna()

exclude_cols = [
    "archivo",
    "condicion",
    "duracion_s",
    "fs"
]

feature_cols = [col for col in df.columns if col not in exclude_cols]

X = df[feature_cols]
y = df["condicion"]

print("\nFeatures used:")
print(feature_cols)

print("\nClasses:")
print(y.unique())


# =========================
# 3. Encode labels
# =========================

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nEncoded classes:")
for idx, cls in enumerate(label_encoder.classes_):
    print(f"{idx} = {cls}")


# =========================
# 4. Train-test split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.25,
    random_state=42,
    stratify=y_encoded
)


# =========================
# 5. Train Random Forest
# =========================

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# =========================
# 6. Evaluation
# =========================

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n=========================")
print("MODEL EVALUATION")
print("=========================")
print("Test accuracy:", round(accuracy, 4))

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )
)


# =========================
# 7. Confusion matrix
# =========================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

disp.plot(values_format="d")
plt.title("MOVA Classification Confusion Matrix")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix_mova.png", dpi=300)
plt.show()


# =========================
# 8. Cross-validation
# =========================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X,
    y_encoded,
    cv=cv,
    scoring="accuracy"
)

print("\nCross-validation scores:", cv_scores)
print("Mean CV accuracy:", round(cv_scores.mean(), 4))
print("Std CV accuracy:", round(cv_scores.std(), 4))


# =========================
# 9. Feature importance
# =========================

importances = pd.Series(
    model.feature_importances_,
    index=feature_cols
).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
importances.head(15).sort_values().plot(kind="barh")
plt.title("Top 15 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance_mova.png", dpi=300)
plt.show()

print("\nFeature importances:")
print(importances)


# =========================
# 10. Save model artifacts
# =========================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/mova_random_forest_model.pkl")
joblib.dump(label_encoder, "models/mova_label_encoder.pkl")
joblib.dump(feature_cols, "models/mova_feature_columns.pkl")

df.to_csv("mova_features_combined.csv", index=False)

print("\nFiles saved successfully:")
print("- models/mova_random_forest_model.pkl")
print("- models/mova_label_encoder.pkl")
print("- models/mova_feature_columns.pkl")
print("- mova_features_combined.csv")
print("- confusion_matrix_mova.png")
print("- feature_importance_mova.png")