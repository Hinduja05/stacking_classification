from src.model import build_stacking_classifier, load_data


def test_model_builds_and_predicts():
    X, y, _, _ = load_data()
    model = build_stacking_classifier()
    model.fit(X, y)
    prediction = model.predict(X.iloc[:1])
    assert prediction.shape == (1,)
