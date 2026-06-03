import os
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "stacking_iris_model.joblib")


def load_data():
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    feature_names = X.columns.tolist()
    target_names = iris.target_names.tolist()
    return X, y, feature_names, target_names


def build_stacking_classifier(random_state=42):
    estimators = [
        ("rf", RandomForestClassifier(n_estimators=50, random_state=random_state)),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
        ("lr", LogisticRegression(max_iter=250, random_state=random_state)),
    ]

    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=GradientBoostingClassifier(random_state=random_state),
        passthrough=True,
        cv=5,
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("stacking", stacking),
    ])
    return pipeline


def train_and_save_model(test_size=0.2, random_state=42):
    X, y, _, target_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    model = build_stacking_classifier(random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return MODEL_PATH, accuracy, report


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model not found. Run `python train.py` first.")
    return joblib.load(MODEL_PATH)
