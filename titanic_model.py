import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

df = pd.read_csv("titanic.csv")
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nSurvival rate:", df["Survived"].mean())

# ---------- EDA plots ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.barplot(x="Sex", y="Survived", data=df, ax=axes[0])
axes[0].set_title("Survival Rate by Sex")

sns.barplot(x="Pclass", y="Survived", data=df, ax=axes[1])
axes[1].set_title("Survival Rate by Passenger Class")

sns.histplot(data=df, x="Age", hue="Survived", kde=True, ax=axes[2], bins=30)
axes[2].set_title("Age Distribution by Survival")

plt.tight_layout()
plt.savefig("eda.png", dpi=150)
plt.close()

# ---------- Preprocessing ----------
data = df.copy()

# Feature engineer Title from Name
data["Title"] = data["Name"].str.extract(r",\s*([^\.]*)\.")
data["Title"] = data["Title"].replace(
    ["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir",
     "Jonkheer", "Dona"], "Rare")
data["Title"] = data["Title"].replace(["Mlle", "Ms"], "Miss")
data["Title"] = data["Title"].replace("Mme", "Mrs")

# Fill missing Age with median age per Title group
data["Age"] = data.groupby("Title")["Age"].transform(lambda x: x.fillna(x.median()))
data["Age"] = data["Age"].fillna(data["Age"].median())

# Fill missing Embarked with mode
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

# Fill missing Fare with median
data["Fare"] = data["Fare"].fillna(data["Fare"].median())

# Family size feature
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

# Drop columns not used
data = data.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

# Encode categoricals
le_sex = LabelEncoder()
data["Sex"] = le_sex.fit_transform(data["Sex"])  # male=1, female=0

data = pd.get_dummies(data, columns=["Embarked", "Title"], drop_first=True)

X = data.drop(columns=["Survived"])
y = data["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)

# ---------- Model 1: Logistic Regression ----------
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
pred_lr = log_reg.predict(X_test)

# ---------- Model 2: Random Forest ----------
rf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

def report(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    return acc, prec, rec, f1

res_lr = report("Logistic Regression", y_test, pred_lr)
res_rf = report("Random Forest", y_test, pred_rf)

# ---------- Confusion matrix plots ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.heatmap(confusion_matrix(y_test, pred_lr), annot=True, fmt="d", cmap="Blues", ax=axes[0])
axes[0].set_title("Logistic Regression")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(confusion_matrix(y_test, pred_rf), annot=True, fmt="d", cmap="Greens", ax=axes[1])
axes[1].set_title("Random Forest")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()

# ---------- Feature importance (Random Forest) ----------
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

print("\nFeature importances:\n", importances)

# Save results summary for the report
with open("results_summary.txt", "w") as f:
    f.write(f"Logistic Regression: acc={res_lr[0]:.4f} prec={res_lr[1]:.4f} rec={res_lr[2]:.4f} f1={res_lr[3]:.4f}\n")
    f.write(f"Random Forest: acc={res_rf[0]:.4f} prec={res_rf[1]:.4f} rec={res_rf[2]:.4f} f1={res_rf[3]:.4f}\n")
    f.write(f"\nTop features:\n{importances.head(8).to_string()}\n")
