import os
import io
import datetime
import streamlit as st
import joblib
import pandas as pd

st.title("Heart Disease Prediction App")


@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)

MODEL_PATH = "model.pkl"
TRANSFORMER_PATH = "transformer.pkl"

model = None
transformer = None

if os.path.exists(MODEL_PATH) and os.path.exists(TRANSFORMER_PATH):
    try:
        model = load_artifact(MODEL_PATH)
        transformer = load_artifact(TRANSFORMER_PATH)
    except Exception as e:
        st.error(f"Failed to load model or transformer: {e}")
else:
    st.error("Missing artifacts: ensure `model.pkl` and `transformer.pkl` are present in this folder.")

# Collect user input (kept simple and explicit)
# Sidebar: presets and help
st.sidebar.title("Input Presets & Help")
PRESETS = {
    "Custom": None,
    "Typical Low Risk": {
        "age": 45,
        "sex": 1,
        "cp": 0,
        "trestbps": 118,
        "chol": 180,
        "fbs": 0,
        "restecg": 0,
        "thalach": 160,
        "exang": 0,
        "oldpeak": 0.2,
        "slope": 2,
        "ca": 0,
        "thal": 2,
    },
    "Typical High Risk": {
        "age": 65,
        "sex": 1,
        "cp": 3,
        "trestbps": 160,
        "chol": 300,
        "fbs": 1,
        "restecg": 1,
        "thalach": 110,
        "exang": 1,
        "oldpeak": 3.0,
        "slope": 0,
        "ca": 2,
        "thal": 3,
    },
}

preset = st.sidebar.selectbox("Choose a preset", list(PRESETS.keys()))
defaults = PRESETS.get(preset) or {}

with st.sidebar.expander("How to use this app", expanded=True):
    st.write(
        "Fill the inputs below (or choose a preset), then click Predict.\n"
        "The transformer expects a few derived features which the app computes automatically."
    )

with st.form(key="input_form"):
    age = st.number_input("Age", min_value=1, max_value=120, value=int(defaults.get("age", 50)))
    sex = st.selectbox("Sex (1=Male, 0=Female)", [0, 1], index=0 if defaults.get("sex", 0) == 0 else 1)
    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3], index=int(defaults.get("cp", 0)))
    trestbps = st.number_input(
        "Resting Blood Pressure", min_value=50, max_value=300, value=int(defaults.get("trestbps", 120))
    )
    chol = st.number_input("Cholesterol", min_value=50, max_value=600, value=int(defaults.get("chol", 200)))
    fbs = st.selectbox("Fasting Blood Sugar > 120?", [0, 1], index=defaults.get("fbs", 0))
    restecg = st.selectbox("Resting ECG", [0, 1, 2], index=int(defaults.get("restecg", 0)))
    thalach = st.number_input("Max Heart Rate", min_value=20, max_value=300, value=int(defaults.get("thalach", 150)))
    exang = st.selectbox("Exercise Induced Angina", [0, 1], index=defaults.get("exang", 0))
    oldpeak = st.number_input(
        "Oldpeak", min_value=0.0, max_value=10.0, value=float(defaults.get("oldpeak", 1.0)), format="%.1f"
    )
    slope = st.selectbox("Slope", [0, 1, 2], index=int(defaults.get("slope", 1)))
    ca = st.selectbox("Major Vessels", [0, 1, 2, 3], index=int(defaults.get("ca", 0)))
    thal = st.selectbox("Thal", [1, 2, 3], index=[1, 2, 3].index(defaults.get("thal", 2)))

    submit = st.form_submit_button("Predict")

input_data = pd.DataFrame([
    {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }
])

# -- Derived features expected by the transformer --
# These are computed from the user inputs. If you have canonical
# formulas from training, replace these with the exact definitions.
input_data["chol_age_ratio"] = input_data["chol"] / input_data["age"]
# Interaction of blood pressure with fasting glucose indicator (fbs is 0/1)
input_data["bp_glucose_interaction"] = input_data["trestbps"] * input_data["fbs"]
# Relative heart rate compared to age
input_data["heart_rate_rel"] = input_data["thalach"] / input_data["age"]
# Simple stress impact proxy: exercise angina multiplied by ST depression
input_data["stress_impact"] = input_data["exang"] * input_data["oldpeak"]

st.subheader("Input Summary")
st.write(input_data)

# Initialize session history
if "history" not in st.session_state:
    st.session_state.history = []

if submit:
    if model is None or transformer is None:
        st.error("Cannot run prediction because model or transformer failed to load.")
    else:
        try:
            with st.spinner("Running prediction..."):
                processed = transformer.transform(input_data)
                prediction = model.predict(processed)[0]

                # Show probability when available
                proba_val = None
                proba_text = ""
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(processed)[0]
                    if len(proba) == 2:
                        proba_val = float(proba[1])
                        proba_text = f" (P= {proba_val:.3f})"
                    else:
                        proba_text = f" (probs= {proba.round(3).tolist()})"

            # Display results: clear and friendly
            if proba_val is not None:
                pct = int(round(proba_val * 100))
                col1, col2 = st.columns([2, 1])
                with col1:
                    if prediction == 1:
                        st.error(f"⚠ High risk of heart disease{proba_text}")
                    else:
                        st.success(f"✔ Low risk of heart disease{proba_text}")
                with col2:
                    st.metric("Risk probability", f"{pct}%")
                    st.progress(pct)
            else:
                if prediction == 1:
                    st.error(f"⚠ High risk of heart disease{proba_text}")
                else:
                    st.success(f"✔ Low risk of heart disease{proba_text}")

            # Save to session history
            record = input_data.to_dict(orient="records")[0]
            record.update({
                "prediction": int(prediction),
                "probability": proba_val if proba_val is not None else None,
                "timestamp": datetime.datetime.now().isoformat(),
            })
            st.session_state.history.append(record)

            # Show history and download
            if st.session_state.history:
                hist_df = pd.DataFrame(st.session_state.history)
                with st.expander("Prediction history (most recent first)"):
                    st.dataframe(hist_df.sort_values(by="timestamp", ascending=False))
                    csv = hist_df.to_csv(index=False)
                    st.download_button("Download history as CSV", data=csv, file_name="predictions_history.csv", mime="text/csv")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
