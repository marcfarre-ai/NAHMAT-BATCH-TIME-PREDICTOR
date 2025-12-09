import traceback

import h2o
import pandas as pd
import streamlit as st

MODEL_PATH = "Prediction_Model.zip"

# ---------- H2O + MODEL (cached, started only once) ----------
@st.cache_resource
def load_h2o_model():
    h2o.init()  # no max_mem_size_GB, no extra kwargs
    model = h2o.import_mojo(MODEL_PATH)
    return model

model = load_h2o_model()

# ---------- STREAMLIT UI ----------
st.set_page_config(page_title="NAHMAT Duration Predictor", page_icon="⏱")

st.title("NAHMAT Batch Duration Predictor")
st.write(
    "Enter batch parameters and click **Predict Duration**. "
    "Output is total batch time in seconds."
)

st.sidebar.header("Batch Inputs")

strike_hold_sec = st.sidebar.number_input(
    "Strike Hold (sec)", min_value=0, max_value=100000, value=14500
)
strike_time_sec = st.sidebar.number_input(
    "Strike Time (sec)", min_value=0, max_value=100000, value=21000
)
boiling_time_sec = st.sidebar.number_input(
    "Boiling Time (sec)", min_value=0, max_value=100000, value=18100
)
graining_sec = st.sidebar.number_input(
    "Graining Time (sec)", min_value=0, max_value=100000, value=7200
)
bx_1st = st.sidebar.number_input(
    "1st Boil Bx", min_value=0.0, max_value=100.0, value=91.8, step=0.01
)
bx_2nd = st.sidebar.number_input(
    "2nd Boil Bx", min_value=0.0, max_value=100.0, value=92.0, step=0.01
)

st.write("### Input Summary")
input_df = pd.DataFrame([{
    "Strike Hold_SEC": strike_hold_sec,
    "Strike time_SEC": strike_time_sec,
    "Boiling time_SEC": boiling_time_sec,
    "Graining_SEC": graining_sec,
    "1st Boil Bx": bx_1st,
    "2nd Boil Bx": bx_2nd,
}])
st.table(input_df)



if st.button("Predict Duration"):
    st.write("✅ Button clicked, building frame...")

    try:
        with st.spinner("Running model..."):
            df_for_model = input_df.copy()
            st.write("Debug – frame sent to model:")
            st.dataframe(df_for_model)

            h2o_frame = h2o.H2OFrame(df_for_model)
            preds = model.predict(h2o_frame).as_data_frame()

        st.write("### Raw prediction frame")
        st.dataframe(preds)

        duration_sec = float(preds["predict"][0])
        duration_min = duration_sec / 60.0

        st.success(
            f"**Predicted Duration**: {duration_sec:,.0f} seconds  "
            f"(≈ {duration_min:,.1f} minutes)"
        )

    except Exception:
        st.error("❌ Prediction failed – see error below.")
        st.code(traceback.format_exc())
