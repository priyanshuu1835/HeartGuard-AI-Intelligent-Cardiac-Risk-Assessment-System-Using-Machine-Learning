import numpy as np
import pickle
import os

# Try to import sklearn, fall back to rule-based model
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')

FEATURE_NAMES = [
    'Age', 'Sex', 'Chest Pain Type', 'Resting Blood Pressure', 'Cholesterol',
    'Fasting Blood Sugar', 'Resting ECG', 'Maximum Heart Rate', 'Exercise-Induced Angina',
    'ST Depression', 'ST Slope', 'Major Vessels', 'Thalassemia'
]

# Explainability packages are optional at import time so the app can still start
# and show a clear status message if either package has not been installed.
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except Exception:
    LimeTabularExplainer = None
    LIME_AVAILABLE = False

# ─── UCI Heart Disease synthetic training data ───────────────────────────────
# Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
#           oldpeak, slope, ca, thal
# Label: 0=no disease, 1=disease

SAMPLE_DATA = [
    # No disease (0)
    [29, 1, 2, 130, 204, 0, 0, 202, 0, 0.0, 2, 0, 2, 0],
    [35, 0, 2, 138, 183, 0, 1, 182, 0, 1.4, 2, 0, 2, 0],
    [41, 0, 1, 130, 204, 0, 0, 172, 0, 1.4, 2, 0, 2, 0],
    [45, 1, 0, 110, 264, 0, 1, 132, 0, 1.2, 1, 0, 3, 0],
    [48, 1, 2, 130, 256, 1, 0, 150, 1, 0.0, 2, 2, 3, 0],
    [52, 0, 2, 136, 196, 0, 0, 169, 0, 0.1, 1, 0, 2, 0],
    [54, 1, 2, 110, 239, 0, 1, 126, 1, 2.8, 1, 1, 3, 0],
    [56, 0, 2, 140, 294, 0, 0, 153, 0, 1.3, 1, 0, 2, 0],
    [58, 1, 2, 130, 213, 0, 1, 140, 0, 0.0, 2, 0, 2, 0],
    [60, 0, 2, 102, 318, 0, 1, 160, 0, 0.0, 2, 1, 2, 0],
    [38, 1, 2, 138, 175, 0, 1, 173, 0, 0.0, 2, 4, 2, 0],
    [44, 1, 2, 120, 226, 0, 1, 169, 0, 0.0, 2, 0, 2, 0],
    [50, 0, 2, 120, 219, 0, 1, 158, 0, 1.6, 1, 0, 2, 0],
    [53, 1, 2, 130, 197, 1, 0, 152, 0, 1.2, 0, 0, 2, 0],
    [55, 0, 0, 128, 205, 0, 1, 130, 1, 2.0, 1, 1, 3, 0],
    [57, 0, 0, 140, 241, 0, 1, 123, 1, 0.2, 1, 0, 3, 0],
    [39, 1, 2, 118, 219, 0, 1, 140, 0, 1.2, 1, 0, 3, 0],
    [42, 1, 0, 136, 315, 0, 1, 125, 1, 1.8, 1, 0, 1, 0],
    [43, 0, 0, 132, 341, 1, 0, 136, 1, 3.0, 1, 0, 3, 0],
    [46, 0, 2, 138, 243, 0, 0, 152, 1, 0.0, 1, 0, 2, 0],
    # Disease (1)
    [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1, 1],
    [67, 1, 0, 160, 286, 0, 0, 108, 1, 1.5, 1, 3, 2, 1],
    [67, 1, 0, 120, 229, 0, 0, 129, 1, 2.6, 1, 2, 3, 1],
    [37, 1, 2, 130, 250, 0, 1, 187, 0, 3.5, 0, 0, 2, 1],
    [41, 0, 1, 130, 204, 0, 0, 172, 0, 1.4, 2, 0, 2, 1],
    [56, 1, 1, 120, 236, 0, 1, 178, 0, 0.8, 2, 0, 2, 1],
    [62, 0, 0, 140, 268, 0, 0, 160, 0, 3.6, 0, 2, 2, 1],
    [57, 0, 0, 120, 354, 0, 1, 163, 1, 0.6, 2, 0, 2, 1],
    [63, 1, 0, 130, 254, 0, 0, 147, 0, 1.4, 1, 1, 3, 1],
    [53, 1, 0, 140, 203, 1, 0, 155, 1, 3.1, 0, 0, 3, 1],
    [57, 1, 0, 140, 192, 0, 1, 148, 0, 0.4, 1, 0, 1, 1],
    [56, 0, 1, 140, 294, 0, 0, 153, 0, 1.3, 1, 0, 2, 1],
    [63, 1, 0, 135, 252, 0, 0, 172, 0, 0.0, 2, 0, 2, 1],
    [44, 1, 1, 130, 233, 0, 1, 179, 1, 0.4, 2, 0, 2, 1],
    [52, 1, 0, 128, 205, 1, 1, 184, 0, 0.0, 2, 0, 2, 1],
    [57, 1, 0, 110, 335, 0, 1, 143, 1, 3.0, 1, 1, 3, 1],
    [54, 1, 0, 125, 273, 0, 0, 152, 0, 0.5, 0, 1, 2, 1],
    [48, 1, 0, 130, 256, 1, 0, 150, 1, 0.0, 2, 2, 3, 1],
    [49, 1, 0, 130, 266, 0, 1, 171, 0, 0.6, 2, 0, 2, 1],
    [64, 1, 3, 110, 211, 0, 0, 144, 1, 1.8, 1, 0, 2, 1],
    [58, 0, 3, 150, 283, 1, 0, 162, 0, 1.0, 2, 0, 2, 1],
    [66, 0, 3, 178, 228, 1, 1, 165, 1, 1.0, 1, 2, 3, 1],
    [43, 1, 0, 150, 247, 0, 1, 171, 0, 1.5, 2, 0, 2, 1],
    [69, 1, 3, 160, 234, 1, 0, 131, 0, 0.1, 1, 1, 2, 1],
    [60, 1, 0, 117, 230, 1, 1, 160, 1, 1.4, 2, 2, 3, 1],
    [64, 1, 0, 128, 263, 0, 1, 105, 1, 0.2, 1, 1, 3, 1],
    [59, 1, 0, 135, 234, 0, 1, 161, 0, 0.5, 1, 0, 3, 1],
    [44, 0, 2, 108, 141, 0, 1, 175, 0, 0.6, 1, 0, 2, 1],
    [42, 1, 0, 140, 226, 0, 1, 178, 0, 0.0, 2, 0, 2, 1],
    [61, 1, 0, 134, 234, 0, 1, 145, 0, 2.6, 1, 2, 3, 1],
]


def train_model():
    """Train and save the heart disease prediction model."""
    if not SKLEARN_AVAILABLE:
        return None

    data = np.array(SAMPLE_DATA)
    X = data[:, :-1]
    y = data[:, -1]

    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=8)
    clf.fit(X, y)

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(clf, f)

    return clf


def load_model():
    """Load the trained model or train a new one."""
    if not SKLEARN_AVAILABLE:
        return None

    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                return pickle.load(f)
        except Exception:
            pass

    return train_model()


def explain_prediction(features: list, model=None) -> dict:
    """Return per-record SHAP and LIME explanations when dependencies are available.

    Contributions are local model explanations, not medical causation. Values are
    for the model's positive (heart-disease) class.
    """
    model = model or load_model()
    result = {
        'shap_available': False,
        'lime_available': False,
        'shap_factors': [],
        'lime_factors': [],
        'explanation_note': 'Model explanations describe factors influencing this prediction; they do not prove medical causation.'
    }
    if model is None or not SKLEARN_AVAILABLE:
        result['explanation_note'] = 'Model-based SHAP/LIME explanations are unavailable because the trained model is unavailable.'
        return result

    row = np.asarray(features, dtype=float).reshape(1, -1)
    background = np.asarray(SAMPLE_DATA, dtype=float)[:, :-1]

    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(row)
            # SHAP versions differ: class outputs can be list-based or 3D arrays.
            if isinstance(values, list):
                vals = np.asarray(values[1 if len(values) > 1 else 0]).reshape(-1)
            else:
                vals = np.asarray(values)
                if vals.ndim == 3:
                    vals = vals[0, :, 1 if vals.shape[-1] > 1 else 0]
                elif vals.ndim == 2:
                    vals = vals[0]
                vals = vals.reshape(-1)
            factors = []
            for i, value in enumerate(vals[:len(FEATURE_NAMES)]):
                factors.append({
                    'name': FEATURE_NAMES[i], 'value': round(float(value), 5),
                    'direction': 'increases' if value > 0 else ('decreases' if value < 0 else 'neutral'),
                    'direction_label': 'Pushes toward higher predicted risk' if value > 0 else ('Pushes toward lower predicted risk' if value < 0 else 'Little or no contribution')
                })
            result['shap_factors'] = sorted(factors, key=lambda x: abs(x['value']), reverse=True)[:8]
            result['shap_available'] = True
        except Exception as exc:
            result['shap_error'] = str(exc)

    if LIME_AVAILABLE:
        try:
            explainer = LimeTabularExplainer(
                training_data=background,
                feature_names=FEATURE_NAMES,
                class_names=['Lower model risk', 'Higher model risk'],
                mode='classification',
                discretize_continuous=True,
                random_state=42
            )
            exp = explainer.explain_instance(
                row[0], model.predict_proba, num_features=8, labels=[1], num_samples=1500
            )
            factors = []
            for label_text, weight in exp.as_list(label=1):
                factors.append({
                    'name': label_text,
                    'value': round(float(weight), 5),
                    'direction': 'increases' if weight > 0 else ('decreases' if weight < 0 else 'neutral'),
                    'direction_label': 'Supports higher-risk prediction' if weight > 0 else ('Supports lower-risk prediction' if weight < 0 else 'Minimal local influence')
                })
            result['lime_factors'] = factors
            result['lime_available'] = True
        except Exception as exc:
            result['lime_error'] = str(exc)

    if not result['shap_available'] and not result['lime_available']:
        result['explanation_note'] = 'SHAP and LIME could not generate an explanation. Install dependencies and check model compatibility.'
    return result


def predict(features: list) -> dict:
    """
    Predict heart disease risk from 13 features.
    Returns dict with: risk_label, risk_percent, risk_level, feature_importance
    """
    model = load_model()

    if model is not None and SKLEARN_AVAILABLE:
        X = np.array([features])
        prob = model.predict_proba(X)[0]
        risk_percent = round(float(prob[1]) * 100, 1)
        prediction = int(model.predict(X)[0])

        # Feature importances
        feature_names = FEATURE_NAMES
        importances = model.feature_importances_
        feature_importance = [
            {'name': feature_names[i], 'value': round(float(importances[i]) * 100, 1)}
            for i in range(len(feature_names))
        ]
        feature_importance.sort(key=lambda x: x['value'], reverse=True)

    else:
        # Rule-based fallback
        age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal = features
        score = 0
        if age > 55: score += 20
        elif age > 45: score += 10
        if sex == 1: score += 5
        if cp == 0: score += 25
        elif cp == 1: score += 15
        elif cp == 2: score += 5
        if trestbps > 140: score += 10
        if chol > 240: score += 10
        if fbs == 1: score += 5
        if thalach < 120: score += 15
        if exang == 1: score += 15
        if oldpeak > 2: score += 10
        if ca > 0: score += ca * 8
        if thal == 1 or thal == 3: score += 10

        risk_percent = min(max(score, 5), 95)
        prediction = 1 if risk_percent >= 50 else 0
        feature_importance = [
            {'name': 'Chest Pain Type', 'value': 25.0},
            {'name': 'Exercise Angina', 'value': 15.0},
            {'name': 'Max Heart Rate', 'value': 14.0},
            {'name': 'Age', 'value': 12.0},
            {'name': 'ST Depression', 'value': 10.0},
            {'name': 'Vessels', 'value': 9.0},
            {'name': 'Resting BP', 'value': 5.0},
            {'name': 'Cholesterol', 'value': 5.0},
            {'name': 'Thalassemia', 'value': 5.0},
        ]

    # Risk level classification
    if risk_percent < 30:
        risk_level = 'low'
        risk_label = 'Low Risk'
        risk_color = '#2ECC71'
    elif risk_percent < 60:
        risk_level = 'moderate'
        risk_label = 'Moderate Risk'
        risk_color = '#F39C12'
    else:
        risk_level = 'high'
        risk_label = 'High Risk'
        risk_color = '#E74C3C'

    explanations = explain_prediction(features, model if model is not None and SKLEARN_AVAILABLE else None)

    return {
        **explanations,
        'prediction': prediction,
        'risk_percent': risk_percent,
        'risk_level': risk_level,
        'risk_label': risk_label,
        'risk_color': risk_color,
        'feature_importance': feature_importance,
        'sklearn_used': SKLEARN_AVAILABLE,
    }


if __name__ == '__main__':
    model = train_model()
    if model:
        print("✅ Model trained successfully!")
    else:
        print("⚠️  scikit-learn not available. Using rule-based model.")
