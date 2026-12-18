import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression

X, y = load_wine(return_X_y=True)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

classifier = make_pipeline(
    StandardScaler(), SVC()
).fit(X_dev, y_dev)

X_reg = np.arange(1, 21).reshape(-1, 1)

y_reg = np.array([
    12, 15, 17, 21, 23,
    28, 31, 36, 39, 45,
    49, 55, 60, 66, 72,
    79, 85, 93, 101, 110
])

Xr_dev, Xr_test, yr_dev, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

regressor = make_pipeline(
    PolynomialFeatures(3, include_bias=False),
    LinearRegression()
).fit(Xr_dev, yr_dev)

results = []

def test(case, inputs, expected, operation, check):
    try:
        actual = operation()
        passed = bool(check(actual))
    except Exception as error:
        actual = str(error)
        passed = False

    results.append(passed)

    print("\nCase:", case)
    print("Input:", inputs)
    print("Expected:", expected)
    print("Actual:", actual)
    print("Result:", "PASS" if passed else "FAIL")


def rejects_empty():
    try:
        classifier.predict(np.empty((0, 13)))
    except ValueError:
        return "ValueError raised"
    return "Input accepted"


def rejects_wrong_shape():
    try:
        regressor.predict([5, 10])
    except ValueError:
        return "ValueError raised"
    return "Input accepted"


test(
    "TC01", "36 held-out wine samples",
    "Prediction shape (36,)",
    lambda: classifier.predict(X_test).shape,
    lambda x: x == (36,)
)

test(
    "TC02", "Single wine sample",
    "One valid wine category",
    lambda: classifier.predict(X_test[:1]),
    lambda x: x.shape == (1,) and x[0] in [0, 1, 2]
)

test(
    "TC03", "Empty classification input",
    "ValueError raised",
    rejects_empty,
    lambda x: x == "ValueError raised"
)

test(
    "TC04", "4 held-out regression samples",
    "Prediction shape (4,)",
    lambda: regressor.predict(Xr_test).shape,
    lambda x: x == (4,)
)

test(
    "TC05", "Distance = 5 km",
    "One finite numeric prediction",
    lambda: regressor.predict([[5]]),
    lambda x: x.shape == (1,) and np.isfinite(x).all()
)

test(
    "TC06", "Duplicate distances: 5, 5",
    "Identical predictions",
    lambda: regressor.predict([[5], [5]]),
    lambda x: np.isclose(x[0], x[1])
)

test(
    "TC07", "Incorrect input shape [5, 10]",
    "ValueError raised",
    rejects_wrong_shape,
    lambda x: x == "ValueError raised"
)

print("\nTEST SUMMARY")
print("Total:", len(results))
print("Passed:", sum(results))
print("Failed:", len(results) - sum(results))