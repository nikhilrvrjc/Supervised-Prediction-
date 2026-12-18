from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score
)

wine = load_wine()
X, y = wine.data, wine.target

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

print("WINE CLASSIFICATION")
print("Total samples:", len(X))
print("Features:", X.shape[1])
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))
print("Classes:", wine.target_names)

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),
    "KNN (k=5)": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),
    "SVM": make_pipeline(
        StandardScaler(), SVC(kernel="rbf")
    )
}

results = {}

print("\nVALIDATION RESULTS")

for name, model in models.items():
    scores = cross_val_score(
        model, X_dev, y_dev,
        cv=cv, scoring="f1_macro"
    )

    results[name] = scores.mean()

    print(f"{name}: {scores.mean():.4f}")
    print(f"Standard deviation: {scores.std():.4f}")

print("\nCONTROLLED VARIATION: KNN")

for k in [3, 7]:
    name = f"KNN (k={k})"

    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    scores = cross_val_score(
        model, X_dev, y_dev,
        cv=cv, scoring="f1_macro"
    )

    models[name] = model
    results[name] = scores.mean()

    print(f"{name}: {scores.mean():.4f}")

best_name = max(results, key=results.get)
best_model = models[best_name]

best_model.fit(X_dev, y_dev)
predictions = best_model.predict(X_test)

print("\nSELECTED MODEL:", best_name)
print("Validation F1:", results[best_name])
print("Test Accuracy:", accuracy_score(y_test, predictions))
print("Test Macro F1:", f1_score(
    y_test, predictions, average="macro"
))

print("\nClassification Report:")
print(classification_report(
    y_test, predictions,
    target_names=wine.target_names,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nSAMPLE PREDICTIONS")

for i in range(5):
    print(
        f"Actual: {wine.target_names[y_test[i]]}, "
        f"Predicted: {wine.target_names[predictions[i]]}"
    )

print("\nPrediction shape:", predictions.shape)

errors = [
    i for i in range(len(y_test))
    if y_test[i] != predictions[i]
]

if errors:
    i = errors[0]
    print("\nMisclassified example:")
    print("Actual:", wine.target_names[y_test[i]])
    print("Predicted:", wine.target_names[predictions[i]])
else:
    print("\nNo misclassification on this test split.")

print("\nLimitation:")
print("Results apply only to this small wine dataset.")