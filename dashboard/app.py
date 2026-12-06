"""FiberWatch Streamlit dashboard for the synthetic GPON prototype."""

from pathlib import Path
import sys
import math
import sqlite3

import pandas as pd
import streamlit as st


# ============================================================
# PATH SETUP
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from config.features import (
    FEATURES,
    FAULT_CLASSES,
    ML_FEATURES,
    MODEL_METADATA,
    TARGET_COLUMN,
    STATUSES,
)

from ml.predict import load_model, predict_fault

from database.db import (
    init_database,
    save_fault_record,
    get_connection,
    update_fault_status,
    save_technician_feedback,
    save_prediction_feedback,
    update_status_and_feedback,
    get_feedback_records,
)


# ============================================================
# DATA
# ============================================================

DATA_PATH = BASE_DIR / "data" / "gpon_dataset_v3.csv"


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="FiberWatch",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM STYLE
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #10161f;
        color: #e8eef7;
    }

    .block-container {
        padding-top: 3.5rem;
        max-width: 1400px;
    }

    [data-testid="stSidebar"] {
        background: #151e29;
    }

    .eyebrow {
        color: #61a7ff;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .12em;
    }

    .title {
        font-size: 2.25rem;
        font-weight: 700;
        margin: .2rem 0;
    }

    .context {
        color: #aab7c8;
        max-width: 900px;
        font-size: 1rem;
    }

    .notice {
        border-left: 3px solid #61a7ff;
        background: #172435;
        padding: .75rem 1rem;
        border-radius: .25rem;
        color: #cbd9e9;
        margin: 1rem 0;
    }

    .result-card {
        padding: 1rem;
        border-radius: .5rem;
        background: #151e29;
        border: 1px solid #293646;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL
# ============================================================

@st.cache_resource
def get_model():
    return load_model()


# ============================================================
# DATASET
# ============================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


# ============================================================
# DATABASE
# ============================================================

@st.cache_resource
def initialize_database():

    init_database()

    return True


# ============================================================
# HEADER
# ============================================================

def page_header(title, description):

    st.markdown(
        "<div class='eyebrow'>FIBERWATCH · PROTOTYPE</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div class='title'>{title}</div>"
        f"<div class='context'>{description}</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class='notice'>
        Synthetic GPON data only. Model results are prototype
        measurements and must not be interpreted as production
        telecom performance.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# DATABASE RECORDS
# ============================================================

def load_fault_records():

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT
                id,
                created_at,
                technician_name,
                customer_id,
                device_id,
                extra_loss_db,
                osnr_db,
                q_db,
                log10_pre_fec_ber,
                rx_power_dbm,
                predicted_class,
                confidence,
                status,
                notes,
                technician_feedback,
                technician_actual_class,
                feedback_notes,
                technician_verified_at
            FROM fault_records
            ORDER BY id DESC
            """
        ).fetchall()

        return pd.DataFrame(
            [dict(row) for row in rows]
        )

    finally:

        connection.close()


# ============================================================
# SIDEBAR
# ============================================================

initialize_database()

with st.sidebar:

    st.title("🌐 FiberWatch")

    st.caption(
        "Optical Network Fault Intelligence"
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Fault Diagnosis",
            "Saved Diagnoses",
            "Feedback History",
            "Data Analysis",
            "Model Performance",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    try:

        get_model()

        st.success(
            "Production model online"
        )

    except Exception as error:

        st.error(
            "Production model unavailable"
        )

        st.caption(
            str(error)
        )

    st.caption(
        f"Model: {MODEL_METADATA['version']}"
    )


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Operations Overview",
        "A concise prototype view of the currently available "
        "dataset, machine-learning model and diagnosis records.",
    )

    try:

        df = load_dataset()

        records_df = load_fault_records()

        cols = st.columns(4)

        cols[0].metric(
            "Prototype measurements",
            f"{len(df):,}",
        )

        cols[1].metric(
            "ML input features",
            len(ML_FEATURES),
        )

        cols[2].metric(
            "Fault classes",
            df[TARGET_COLUMN].nunique(),
        )

        cols[3].metric(
            "Saved diagnoses",
            len(records_df),
        )

        st.subheader(
            "Prototype class distribution"
        )

        st.bar_chart(
            df[TARGET_COLUMN]
            .value_counts()
            .sort_index()
        )

    except Exception as error:

        st.error(
            f"Overview could not be loaded: {error}"
        )


# ============================================================
# FAULT DIAGNOSIS
# ============================================================

elif page == "Fault Diagnosis":

    page_header(
        "Optical Fault Diagnosis",
        "Enter optical measurements collected from the network. "
        "FiberWatch converts the raw Pre-FEC BER into the "
        "representation expected by the trained model.",
    )

    st.subheader(
        "Technician Information"
    )

    technician_col, customer_col, device_col = st.columns(3)

    with technician_col:

        technician_name = st.text_input(
            "Technician name",
            placeholder="Enter technician name",
        )

    with customer_col:

        customer_id = st.text_input(
            "Customer ID",
            placeholder="Enter customer ID",
        )

    with device_col:

        device_id = st.text_input(
            "Device / ONT ID",
            placeholder="Enter device ID",
        )

    st.divider()

    st.subheader(
        "Optical Measurements"
    )

    st.caption(
        "Enter the values exactly as measured by the technician. "
        "Pre-FEC BER is entered as the raw BER value."
    )

    # --------------------------------------------------------
    # MEASUREMENT FORM
    # --------------------------------------------------------

    with st.form("diagnosis"):

        entries = {}

        raw_ber = None

        columns = st.columns(3)

        for index, feature in enumerate(ML_FEATURES):

            definition = FEATURES[feature]

            with columns[index % 3]:

                display_name = definition["display_name"]
                unit = definition["unit"]

                # ------------------------------------------------
                # PRE-FEC BER
                # ------------------------------------------------

                if feature == "log10_pre_fec_ber":

                    st.markdown(
                        "**Pre-FEC BER**"
                    )

                    st.caption(
                        "Bit error rate measured before FEC correction. "
                        "Example: 5.6e-22"
                    )

                    ber_text = st.text_input(
                        "Pre-FEC BER",
                        value="1e-10",
                        key="pre_fec_ber_input",
                        help=(
                            "Use scientific notation when necessary. "
                            "Example: 5.63e-22"
                        ),
                        label_visibility="collapsed",
                    )

                    try:

                        raw_ber = float(
                            ber_text.replace(",", ".")
                        )

                        if not math.isfinite(raw_ber) or raw_ber <= 0:
                            raise ValueError

                        if raw_ber >= 1:
                            raise ValueError

                        entries[feature] = math.log10(
                            raw_ber
                        )

                        st.caption(
                            f"Model value: "
                            f"log10(BER) = "
                            f"{entries[feature]:.5f}"
                        )

                    except ValueError:

                        raw_ber = None

                        entries[feature] = None

                        st.warning(
                            "Enter a valid BER between 0 and 1."
                        )

                # ------------------------------------------------
                # OTHER MEASUREMENTS
                # ------------------------------------------------

                else:

                    help_text = ""

                    if feature == "extra_loss_dB":

                        help_text = (
                            "Additional optical loss measured "
                            "on the optical path."
                        )

                    elif feature == "osnr_dB":

                        help_text = (
                            "Optical Signal-to-Noise Ratio."
                        )

                    elif feature == "q_dB":

                        help_text = (
                            "Q-factor reported by the "
                            "optical measurement system."
                        )

                    elif feature == "rx_power_dBm":

                        help_text = (
                            "Received optical power measured "
                            "at the receiver."
                        )

                    entries[feature] = st.number_input(
                        f"{display_name}"
                        + (f" ({unit})" if unit else ""),
                        value=float(
                            definition["default"]
                        ),
                        min_value=float(
                            definition["min"]
                        ),
                        max_value=float(
                            definition["max"]
                        ),
                        step=float(
                            definition["step"]
                        ),
                        help=help_text,
                    )

        st.divider()

        submitted = st.form_submit_button(
            "Run Fault Diagnosis",
            type="primary",
            use_container_width=True,
        )

    # --------------------------------------------------------
    # RUN DIAGNOSIS
    # --------------------------------------------------------

    if submitted:
        st.session_state.pop("diagnosis_snapshot", None)

        if raw_ber is None:

            st.error(
                "Please enter a valid Pre-FEC BER value."
            )

        elif any(
            value is None
            for value in entries.values()
        ):

            st.error(
                "Please enter valid values for all measurements."
            )

        else:

            try:

                # ------------------------------------------------
                # RUN MODEL
                # ------------------------------------------------

                result = predict_fault(
                    extra_loss_dB=entries["extra_loss_dB"],
                    osnr_dB=entries["osnr_dB"],
                    q_dB=entries["q_dB"],
                    pre_fec_ber=raw_ber,
                    rx_power_dBm=entries["rx_power_dBm"],
                )

                st.session_state["diagnosis_snapshot"] = (result, dict(entries), raw_ber, technician_name, customer_id, device_id)

            except ValueError as error:

                st.warning(
                    str(error)
                )

            except Exception as error:

                st.error(
                    "Diagnosis could not be completed."
                )

                st.caption(
                    str(error)
                )


    if "diagnosis_snapshot" in st.session_state:
        result, entries, raw_ber, technician_name, customer_id, device_id = st.session_state["diagnosis_snapshot"]
        st.caption("Scores are uncalibrated; 70% and 90% are heuristic review thresholds.")
        st.divider()

        st.subheader(
            "Diagnosis Result"
        )

        # ------------------------------------------------
        # RESULT METRICS
        # ------------------------------------------------

        a, b, c = st.columns(3)

        a.metric(
            "Predicted Fault",
            result["fault_name"],
        )

        b.metric(
            "Model Confidence",
            f"{result['confidence']:.2%}",
        )

        if result["confidence"] >= 0.90:

            assessment = "High confidence"

        elif result["confidence"] >= 0.70:

            assessment = "Moderate confidence"

        else:

            assessment = "Review required"

        c.metric(
            "Assessment",
            assessment,
        )

        # ------------------------------------------------
        # PROBABILITIES
        # ------------------------------------------------

        st.subheader(
            "Class Probabilities"
        )

        probability_df = pd.DataFrame(
            {
                "Fault class": [
                    FAULT_CLASSES.get(
                        key,
                        f"Fault Class {key}",
                    )
                    for key in result["probabilities"]
                ],
                "Probability": [
                    value
                    for value in result["probabilities"].values()
                ],
            }
        )

        st.bar_chart(
            probability_df.set_index(
                "Fault class"
            )
        )

        # ------------------------------------------------
        # PREPROCESSING DETAILS
        # ------------------------------------------------

        with st.expander(
            "Show model preprocessing"
        ):

            st.write(
                "The technician enters the raw "
                "Pre-FEC BER value. FiberWatch converts "
                "it to log10(BER) before sending the "
                "measurement to the model."
            )

            preprocessing_df = pd.DataFrame(
                {
                    "Measurement": [
                        "Pre-FEC BER",
                        "log10(Pre-FEC BER)",
                    ],
                    "Value": [
                        f"{raw_ber:.6e}",
                        f"{result['log10_pre_fec_ber']:.5f}",
                    ],
                }
            )

            st.dataframe(
                preprocessing_df,
                use_container_width=True,
                hide_index=True,
            )

        # ------------------------------------------------
        # SAVE RECORD
        # ------------------------------------------------

        st.subheader(
            "Save Diagnosis"
        )

        status = st.selectbox(
            "Status",
            [
                "New",
                "In Progress",
                "Resolved",
                "Closed",
            ],
            key="diagnosis_status",
        )

        notes = st.text_area(
            "Engineer / technician notes",
            placeholder=(
                "Optional notes about the measurement, "
                "inspection or final diagnosis..."
            ),
            key="diagnosis_notes",
        )

        if st.button(
            "Save Diagnosis Record",
            type="secondary",
            use_container_width=True,
        ):

            record_id = save_fault_record(
                technician_name=technician_name,
                customer_id=customer_id,
                device_id=device_id,
                extra_loss_db=entries["extra_loss_dB"],
                osnr_db=entries["osnr_dB"],
                q_db=entries["q_dB"],
                log10_pre_fec_ber=result[
                    "log10_pre_fec_ber"
                ],
                rx_power_dbm=entries["rx_power_dBm"],
                predicted_class=result[
                    "prediction"
                ],
                confidence=result[
                    "confidence"
                ],
                status=status,
                notes=notes,
            )

            st.success(
                f"Diagnosis saved successfully. "
                f"Record ID: {record_id}"
            )

        st.info(
            "Recommended next step: verify the measurements, "
            "inspect the affected optical components, and "
            "record the engineer's final diagnosis separately "
            "from the model prediction."
        )

# ============================================================
# SAVED DIAGNOSES
# ============================================================

elif page == "Saved Diagnoses":

    page_header(
        "Saved Diagnoses",
        "Previously recorded FiberWatch fault diagnosis results.",
    )

    try:

        records_df = load_fault_records()

        if records_df.empty:

            st.info(
                "No diagnosis records have been saved yet."
            )

        else:

            st.metric(
                "Total saved records",
                len(records_df),
            )

            st.divider()

            display_df = records_df.copy()

            display_df["predicted_class"] = (
                display_df["predicted_class"]
                .apply(
                    lambda value: FAULT_CLASSES.get(
                        int(value),
                        f"Fault Class {value}",
                    )
                )
            )

            display_df["confidence"] = (
                display_df["confidence"]
                .map(
                    lambda value: f"{value:.2%}"
                )
            )

            display_df["technician_actual_class"] = (
                display_df["technician_actual_class"]
                .apply(
                    lambda value: FAULT_CLASSES.get(
                        int(value), "-"
                    ) if pd.notna(value) else "-"
                )
            )

            display_df = display_df.rename(
                columns={
                    "id": "ID",
                    "created_at": "Created",
                    "technician_name": "Technician",
                    "customer_id": "Customer",
                    "device_id": "Device",
                    "extra_loss_db": "Extra Loss (dB)",
                    "osnr_db": "OSNR (dB)",
                    "q_db": "Q (dB)",
                    "log10_pre_fec_ber": "log10 Pre-FEC BER",
                    "rx_power_dbm": "RX Power (dBm)",
                    "predicted_class": "Predicted Fault",
                    "confidence": "Confidence",
                    "status": "Status",
                    "notes": "Notes",
                    "technician_feedback": "Technician Feedback",
                    "technician_actual_class": "Verified Fault",
                    "feedback_notes": "Feedback Notes",
                    "technician_verified_at": "Verified At",
                }
            )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
            )

            record_id = st.selectbox("Record ID", records_df["id"].tolist())
            selected_record = records_df.loc[
                records_df["id"] == int(record_id)
            ].iloc[0]

            st.divider()
            st.subheader("Selected Diagnosis")

            detail_col1, detail_col2, detail_col3 = st.columns(3)
            detail_col1.metric(
                "Original Prediction",
                FAULT_CLASSES.get(
                    int(selected_record["predicted_class"]),
                    f"Fault Class {selected_record['predicted_class']}",
                ),
            )
            detail_col2.metric(
                "Model Confidence",
                f"{float(selected_record['confidence']):.2%}",
            )
            detail_col3.metric(
                "Operational Status",
                selected_record["status"],
            )

            measurement_df = pd.DataFrame(
                {
                    "Measurement": [
                        "Extra Optical Loss (dB)",
                        "OSNR (dB)",
                        "Q-factor (dB)",
                        "log10 Pre-FEC BER",
                        "RX Power (dBm)",
                    ],
                    "Value": [
                        selected_record["extra_loss_db"],
                        selected_record["osnr_db"],
                        selected_record["q_db"],
                        selected_record["log10_pre_fec_ber"],
                        selected_record["rx_power_dbm"],
                    ],
                }
            )
            st.dataframe(measurement_df, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("Update Status and Technician Feedback")

            new_status = st.selectbox(
                "Updated operational status",
                STATUSES,
                index=max(0, STATUSES.index(selected_record["status"])),
                key=f"status_{record_id}",
            )

            feedback_answer = st.radio(
                "Is the original model prediction correct?",
                (
                    "Yes - The prediction is correct.",
                    "No - The prediction is incorrect.",
                    "Uncertain - Further inspection is required.",
                ),
                key=f"feedback_answer_{record_id}",
            )

            actual_class = None
            if feedback_answer.startswith("No"):
                actual_class = st.selectbox(
                    "Select the actual fault class",
                    options=list(FAULT_CLASSES.keys()),
                    format_func=lambda value: FAULT_CLASSES[value],
                    key=f"actual_class_{record_id}",
                )

            feedback_notes = st.text_area(
                "Technician Notes",
                placeholder="Explain the inspection result, why the prediction was incorrect, or provide additional observations.",
                key=f"feedback_notes_{record_id}",
            )

            feedback_by = st.text_input(
                "Feedback by",
                value=selected_record["technician_name"] or "",
                key=f"feedback_by_{record_id}",
            )

            if st.button("Save Status and Feedback", type="primary"):
                answer = (
                    "Yes" if feedback_answer.startswith("Yes")
                    else "No" if feedback_answer.startswith("No")
                    else "Uncertain"
                )

                if answer == "No" and actual_class is None:
                    st.error("Select the actual fault class before saving.")
                else:
                    try:
                        saved = update_status_and_feedback(
                            record_id=int(record_id),
                            status=new_status,
                            is_prediction_correct=answer,
                            feedback_by=feedback_by,
                            model_version=str(MODEL_METADATA["version"]),
                            technician_notes=feedback_notes or None,
                            actual_class=actual_class,
                        )

                        if saved:
                            st.success("Status and technician feedback saved together.")
                        else:
                            st.warning("The diagnosis record was not found.")
                    except Exception as error:
                        st.error(f"Changes could not be saved: {error}")

    except Exception as error:

        st.error(
            f"Saved diagnoses could not be loaded: {error}"
        )


# ============================================================
# DATA ANALYSIS
# ============================================================

elif page == "Feedback History":

    page_header(
        "Feedback History",
        "Technician-verified predictions and Human-in-the-Loop feedback records.",
    )

    try:
        feedback_records = get_feedback_records()

        if not feedback_records:
            st.info("No technician feedback records have been saved yet.")
        else:
            feedback_df = pd.DataFrame(feedback_records)

            yes_count = int((feedback_df["is_prediction_correct"] == "Yes").sum())
            no_count = int((feedback_df["is_prediction_correct"] == "No").sum())
            uncertain_count = int((feedback_df["is_prediction_correct"] == "Uncertain").sum())

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Feedback", len(feedback_df))
            col2.metric("Confirmed Correct", yes_count)
            col3.metric("Confirmed Incorrect", no_count)
            col4.metric("Uncertain", uncertain_count)

            st.divider()

            class_counts = feedback_df["original_predicted_class"].value_counts().sort_index()
            class_df = pd.DataFrame(
                {
                    "Fault Class": [FAULT_CLASSES.get(int(index), f"Fault Class {index}") for index in class_counts.index],
                    "Feedback Count": class_counts.values,
                }
            )
            st.subheader("Original Predicted-Class Feedback Distribution")
            st.bar_chart(class_df.set_index("Fault Class"))

            corrected_df = feedback_df[feedback_df["is_prediction_correct"] == "No"].copy()
            st.subheader("Technician-Corrected Classes")
            if corrected_df.empty:
                st.info("No incorrect predictions have been corrected yet.")
            else:
                corrected_df["actual_class"] = corrected_df["actual_class"].apply(
                    lambda value: FAULT_CLASSES.get(int(value), f"Fault Class {value}")
                )
                corrected_counts = corrected_df["actual_class"].value_counts()
                st.bar_chart(corrected_counts)

            display_df = feedback_df.copy()
            display_df["original_predicted_class"] = display_df["original_predicted_class"].apply(
                lambda value: FAULT_CLASSES.get(int(value), f"Fault Class {value}")
            )
            display_df["actual_class"] = display_df["actual_class"].apply(
                lambda value: FAULT_CLASSES.get(int(value), "-") if pd.notna(value) else "-"
            )
            display_df["original_prediction_confidence"] = display_df["original_prediction_confidence"].map(
                lambda value: f"{value:.2%}"
            )
            display_df = display_df.rename(columns={
                "fault_record_id": "Fault Record ID",
                "original_predicted_class": "Original Prediction",
                "actual_class": "Actual Fault Class",
                "is_prediction_correct": "Prediction Correct",
                "feedback_by": "Technician",
                "feedback_at": "Feedback Timestamp",
                "technician_notes": "Technician Notes",
                "model_version": "Model Version",
                "original_prediction_confidence": "Prediction Confidence",
                "verification_status": "Verification Status",
            })

            st.dataframe(
                display_df[[
                    "Fault Record ID",
                    "Original Prediction",
                    "Actual Fault Class",
                    "Prediction Correct",
                    "Technician",
                    "Feedback Timestamp",
                    "Technician Notes",
                    "Model Version",
                    "Prediction Confidence",
                    "Verification Status",
                ]],
                use_container_width=True,
                hide_index=True,
            )

    except Exception as error:
        st.error(f"Feedback history could not be loaded: {error}")

elif page == "Data Analysis":

    page_header(
        "Data Analysis",
        "Quality and distribution checks for the synthetic "
        "training dataset.",
    )

    try:

        df = load_dataset()

        a, b, c, d = st.columns(4)

        a.metric(
            "Records",
            f"{len(df):,}",
        )

        b.metric(
            "Features",
            len(ML_FEATURES),
        )

        c.metric(
            "Missing values",
            int(df.isna().sum().sum()),
        )

        d.metric(
            "Classes",
            df[TARGET_COLUMN].nunique(),
        )

        left, right = st.columns(2)

        with left:

            st.subheader(
                "Class distribution"
            )

            st.bar_chart(
                df[TARGET_COLUMN]
                .value_counts()
                .sort_index()
            )

        with right:

            st.subheader(
                "Feature summary"
            )

            st.dataframe(
                df[ML_FEATURES].describe().T,
                use_container_width=True,
            )

        st.subheader(
            "Dataset Quality"
        )

        quality_df = pd.DataFrame(
            {
                "Feature": df.columns,
                "Data Type": [
                    str(df[column].dtype)
                    for column in df.columns
                ],
                "Missing": [
                    int(df[column].isna().sum())
                    for column in df.columns
                ],
                "Unique Values": [
                    int(df[column].nunique())
                    for column in df.columns
                ],
            }
        )

        st.dataframe(
            quality_df,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader(
            "Dataset Preview"
        )

        st.dataframe(
            df.head(25),
            use_container_width=True,
        )

    except Exception as error:

        st.error(
            f"Dataset could not be loaded: {error}"
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

else:

    page_header(
        "Model Performance",
        "Evaluation metrics of the current promoted model "
        "on the synthetic prototype dataset.",
    )

    cols = st.columns(4)

    for column, label, key in zip(
        cols,
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
        ],
        [
            "accuracy",
            "precision",
            "recall",
            "f1",
        ],
    ):

        column.metric(
            label,
            f"{MODEL_METADATA[key]:.2%}",
        )

    st.subheader(
        "Model Registry Summary"
    )

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Model": MODEL_METADATA["name"],
                    "Version": MODEL_METADATA["version"],
                    "CV weighted F1": MODEL_METADATA["cv_f1"],
                    "CV standard deviation": MODEL_METADATA["cv_std"],
                }
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(str(MODEL_METADATA.get("parameters", {})))
    if "feature_importance" in MODEL_METADATA:
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(MODEL_METADATA["feature_importance"]))


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "FiberWatch · Machine Learning Based GPON Fault Diagnosis Prototype"
)