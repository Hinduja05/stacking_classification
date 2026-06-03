import streamlit as st
import numpy as np
from src.model import load_data, load_model, train_and_save_model


def get_feature_inputs(feature_names, X):
    inputs = {}
    for feature in feature_names:
        min_val = float(X[feature].min())
        max_val = float(X[feature].max())
        mean_val = float(X[feature].mean())
        step = (max_val - min_val) / 100.0
        inputs[feature] = st.sidebar.slider(
            feature,
            min_value=min_val,
            max_value=max_val,
            value=mean_val,
            step=step if step > 0 else 0.1,
        )
    return inputs


def main():
    st.set_page_config(page_title="Iris Stacking Classifier", layout="wide")
    st.title("Iris Stacking Classifier")
    st.write("Use the sidebar to enter Iris feature values and see the model prediction.")

    X, y, feature_names, target_names = load_data()

    try:
        model = load_model()
        st.success("Loaded trained model from disk.")
    except FileNotFoundError:
        st.warning("Trained model not found. Training a fresh model now...")
        model_path, accuracy, report = train_and_save_model()
        model = load_model()
        st.success(f"Model trained and saved to {model_path}")
        st.write(f"Validation accuracy: {accuracy:.4f}")

    inputs = get_feature_inputs(feature_names, X)
    input_vector = np.array([inputs[feature] for feature in feature_names]).reshape(1, -1)
    label = model.predict(input_vector)[0]
    proba = model.predict_proba(input_vector)[0]

    st.subheader("Prediction")
    st.write(f"**Predicted class:** {target_names[label]}")
    st.write("**Class probabilities:**")
    prob_table = {target_names[i]: float(proba[i]) for i in range(len(target_names))}
    st.json(prob_table)

    with st.expander("Dataset overview"):
        st.write("### Iris Dataset Sample")
        st.dataframe(X.head())
        st.write("### Target distribution")
        st.bar_chart(y.value_counts())

    with st.expander("Model details"):
        st.write("This app uses a StackingClassifier with:")
        st.write("- RandomForestClassifier\n- KNeighborsClassifier\n- LogisticRegression\n- GradientBoostingClassifier as final estimator")


if __name__ == "__main__":
    main()
