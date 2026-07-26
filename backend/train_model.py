"""
train_model.py

Generates a physically-grounded synthetic conjunction-risk training set
and trains a Random Forest classifier on it, saving the result as
conjunction_rf_model.joblib for risk_model.py to load.

WHY SYNTHETIC DATA: you don't have your original Orbital Tracker training
set saved, so this builds a new dataset from orbital-mechanics-informed
rules rather than leaving you with no model at all. If you still have your
original training CSV/data somewhere, use that instead — real data will
always be more defensible in a viva than synthetic data. If you go this
route, be upfront about it in your report: state clearly that training
data was synthetically generated using physically-motivated rules (miss
distance, relative velocity, combined object size), since a reviewer will
ask, and hiding it is worse than stating it plainly.

FEATURES (must match extract_features() in risk_model.py exactly):
    1. altitude_km            — orbital altitude of the primary object
    2. relative_speed_km_s    — relative velocity between the two objects
    3. nearest_neighbor_km    — distance to closest tracked object (miss distance proxy)
    4. combined_radius_m      — sum of both objects' physical radii (size proxy)

LABEL:
    1 = high conjunction risk, 0 = low/no risk

Run this once to produce the model file:
    python train_model.py
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

RNG = np.random.default_rng(seed=42)
N_SAMPLES = 8000


def generate_synthetic_dataset(n=N_SAMPLES):
    """
    Simulates realistic LEO conjunction scenarios. The generating rule is
    physically motivated (closer objects + higher relative velocity + larger
    combined size => higher risk) but adds noise so the problem isn't
    trivially linearly separable — this gives the Random Forest something
    real to learn rather than memorizing a simple threshold.
    """
    altitude_km = RNG.uniform(300, 2000, n)
    relative_speed_km_s = RNG.uniform(0.1, 15.0, n)  # LEO crossing orbits can exceed 14 km/s
    nearest_neighbor_km = RNG.exponential(scale=15.0, size=n)
    combined_radius_m = RNG.uniform(0.5, 25.0, n)  # debris fragments to large satellites/stations

    # Physically-motivated risk score before noise:
    # risk increases as miss distance shrinks, relative speed rises, and
    # combined size grows (bigger objects = bigger effective collision cross-section)
    raw_risk = (
        (1.0 / (nearest_neighbor_km + 0.5)) * 8.0
        + (relative_speed_km_s / 15.0) * 2.0
        + (combined_radius_m / 25.0) * 1.5
    )

    # Add noise to avoid a trivial decision boundary
    noise = RNG.normal(0, 1.0, n)
    risk_signal = raw_risk + noise

    # Threshold into binary label — top ~12% flagged as high risk,
    # roughly matching real-world conjunction rarity
    threshold = np.percentile(risk_signal, 88)
    labels = (risk_signal > threshold).astype(int)

    X = np.column_stack([altitude_km, relative_speed_km_s, nearest_neighbor_km, combined_radius_m])
    y = labels
    return X, y


def train_and_save():
    X, y = generate_synthetic_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",  # dataset is imbalanced (risk events are rare)
        random_state=42,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["low/medium", "high"]))

    feature_names = ["altitude_km", "relative_speed_km_s", "nearest_neighbor_km", "combined_radius_m"]
    importances = clf.feature_importances_
    print("\nFeature importances:")
    for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
        print(f"  {name}: {imp:.3f}")

    joblib.dump(clf, "conjunction_rf_model.joblib")
    print("\nSaved model to conjunction_rf_model.joblib")


if __name__ == "__main__":
    train_and_save()
