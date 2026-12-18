import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import (
    train_test_split, cross_val_score, KFold
)
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)

# Synthetic delivery distance in kilometres
X = np.arange(1, 21, dtype=float).reshape(-1, 1)

# Fictional delivery time in minutes
y = np.array([
    12, 15, 17, 21, 23,
    28, 31, 36, 39, 45,
    49, 55, 60, 66, 72,
    79, 85, 93, 101, 110
], dtype=float)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("DELIVERY TIME REGRESSION")
print("Total samples:", len(X))
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))

cv = KFold(
    n_splits=5, shuffle=True, random_state=42
)

models = {
    "Dummy Regressor": DummyRegressor(
        strategy="mean"
    ),
    "Linear Regression": LinearRegression(),
    "Polynomial Degree 2": make_pipeline(
        PolynomialFeatures(2, include_bias=False),
        LinearRegression()
    )
}

results = {}

print("\nVALIDATION RESULTS")

for name, model in models.items():
    scores = -cross_val_score(
        model, X_dev, y_dev,
        cv=cv, scoring="neg_mean_absolute_error"
    )

    results[name] = scores.mean()

    print(f"{name}: MAE = {scores.mean():.4f}")
    print(f"Standard deviation: {scores.std():.4f}")

print("\nCONTROLLED VARIATION")

name = "Polynomial Degree 3"

model = make_pipeline(
    PolynomialFeatures(3, include_bias=False),
    LinearRegression()
)

scores = -cross_val_score(
    model, X_dev, y_dev,
    cv=cv, scoring="neg_mean_absolute_error"
)

models[name] = model
results[name] = scores.mean()

print(f"{name}: MAE = {scores.mean():.4f}")

best_name = min(results, key=results.get)
best_model = models[best_name]

best_model.fit(X_dev, y_dev)
predictions = best_model.predict(X_test)

print("\nSELECTED MODEL:", best_name)
print("Validation MAE:", results[best_name])
print("Test MAE:", mean_absolute_error(
    y_test, predictions
))
print("Test RMSE:", np.sqrt(
    mean_squared_error(y_test, predictions)
))
print("Test R2:", r2_score(y_test, predictions))

print("\nACTUAL VS PREDICTED")

for distance, actual, predicted in zip(
    X_test, y_test, predictions
):
    print(
        f"Distance: {distance[0]:.1f} km, "
        f"Actual: {actual:.2f} min, "
        f"Predicted: {predicted:.2f} min, "
        f"Absolute error: {abs(actual-predicted):.2f}"
    )

print("\nPrediction shape:", predictions.shape)

new_distances = np.array([[5], [10], [15]])
new_predictions = best_model.predict(new_distances)

print("\nSAMPLE PREDICTIONS")

for distance, prediction in zip(
    new_distances, new_predictions
):
    print(
        f"{distance[0]} km: "
        f"{prediction:.2f} minutes"
    )

# Generate regression plot
output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(exist_ok=True)

x_curve = np.linspace(1, 20, 200).reshape(-1, 1)

plt.figure(figsize=(9, 6))

plt.scatter(
    X_dev.ravel(), y_dev,
    label="Development data"
)

plt.scatter(
    X_test.ravel(), y_test,
    marker="x", label="Held-out data"
)

plt.plot(
    x_curve.ravel(),
    best_model.predict(x_curve),
    label=best_name
)

plt.xlabel("Delivery Distance (km)")
plt.ylabel("Delivery Time (minutes)")
plt.title("Delivery Time Regression")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "regression_plot.png",
    dpi=300
)

plt.close()

print("\nPlot saved: outputs/regression_plot.png")

print("\nLimitation:")
print("Synthetic data does not represent real traffic,")
print("weather or delivery conditions.")