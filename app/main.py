import streamlit as st
import pandas as pd
import sys
import os

# Add project root to Python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

IMAGE_PATH = os.path.join(BASE_DIR, "assets", "icon-credit-card.jpg")
if os.path.exists(IMAGE_PATH):
    st.image(IMAGE_PATH, width=100)
else:
    st.error(f"Image not found: {IMAGE_PATH}")

    st.set_page_config(page_title="CreditGuard AI", page_icon=IMAGE_PATH, layout="wide")

from utils.prediction import load_model

st.title(" Credit Card Fraud Detection")
st.write("Upload transaction details to check for fraudulent activity.")


# --------------------------------------------------
# 3. Color styling
# --------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background: #FFFFFF;
        }

        .block-container {
            max-width: 1250px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

    h1 {
    color: #4D96FF !important;
    font-size: 2.7rem !important;
    font-weight: 850 !important;
        }

    h2 {
    color: #4D96FF !important;
    font-size: 1.8rem !important;
       }

    h3 {
    color: #4D96FF !important;
    font-size: 1.35rem !important;
        }

    p, label, .stMarkdown, li {
    font-size: 24px !important;
    line-height: 1.6 !important;
        }

    .subtitle {
        color: #4D96FF;
        font-size: 24px !important;
        margin-top: 0;
                }

    .section-card {
        background: #FFFFFF;
                                border: 2px solid #4D96FF;
                                border-radius: 18px;
                                padding: 22px 24px;
                                margin: 12px 0 20px 0;
                            }

                            [data-testid="stFileUploader"] {
                                background: #FFFFFF;
                                    border: 2px dashed #4D96FF;
                                    border-radius: 16px;
                                    padding: 18px;
                                }

                                [data-testid="stFileUploader"] label {
                                    color: #4D96FF !important;
                                        font-size: 24px !important;
                                        font-weight: 700 !important;
                                    }

                                    .stButton > button {
                                        background: #4D96FF;
                                            color: #FFFFFF;
                                                border: none;
                                                border-radius: 12px;
                                                min-height: 3.2rem;
                                                padding: 0.65rem 2rem;
                                                font-size: 24px !important;
                                                font-weight: 750;
                                                width: 100%;
                                            }

                                            .stButton > button:hover {
                                                background: #6BCB77;
                                                    color: #FFFFFF;
                                                    }

                                                    .result-card {
                                                        border-radius: 18px;
                                                        padding: 24px;
                                                        margin: 12px 0 18px 0;
                                                        text-align: center;
                                                        border: 2px solid;
                                                    }

                                                    .fraud-card {
                                                        background: #FFFFFF;
                                                            border-color: #FF6B6B;
                                                                color: #FF6B6B;
                                                                }

                                                                .genuine-card {
                                                                    background: #FFFFFF;
                                                                        border-color: #6BCB77;
                                                                            color: #6BCB77;
                                                                            }

                                                                            .result-title {
                                                                                font-size: 28px !important;
                                                                                font-weight: 850;
                                                                                margin-bottom: 8px;
                                                                            }

                                                                            .result-description {
                                                                                font-size: 24px !important;
                                                                                font-weight: 550;
                                                                            }

                                                                            .probability-card {
                                                                                border-radius: 16px;
                                                                                padding: 20px;
                                                                                text-align: center;
                                                                                margin: 10px 0 20px 0;
                                                                            }

                                                                            .probability-fraud {
                                                                                background: #FFFFFF;
                                                                                    border: 2px solid #FF6B6B;
                                                                                    color: #FF6B6B;
                                                                                    }

                                                                                    .probability-genuine {
                                                                                        background: #FFFFFF;
                                                                                            border: 2px solid #6BCB77;
                                                                                            color: #6BCB77;
                                                                                            }

                                                                                            .probability-label {
                                                                                                font-size: 24px !important;
                                                                                                font-weight: 700;
                                                                                            }

                                                                                            .probability-value {
                                                                                                font-size: 42px !important;
                                                                                                line-height: 1.3;
                                                                                                font-weight: 900;
                                                                                            }

                                                                                            [data-testid="stMetric"] {
                                                                                                background: #FFFFFF;
                                                                                                    border: 1px solid #4D96FF;
                                                                                                    border-radius: 14px;
                                                                                                    padding: 16px;
                                                                                                }

                                                                                                [data-testid="stMetricValue"] {
                                                                                                    font-size: 28px !important;
                                                                                                }

                                                                                                [data-testid="stDataFrame"] {
                                                                                                    border: 1px solid #4D96FF;
                                                                                                    border-radius: 12px;
                                                                                                    overflow: hidden;
                                                                                                }

                                    [data-testid="stAlert"] {
                                    border-radius: 12px;
                                    }

@media (max-width: 700px) {

    h1 {
font-size: 2rem !important;
}

                            .block-container {
                            padding-left: 1rem;
                            padding-right: 1rem;
}

.probability-value {
font-size: 42px !important;
}

}

</style>
""",
    unsafe_allow_html=True,
)

# Load model
try:
    model = load_model()
    st.success("Machine Learning Model Loaded Successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# Upload CSV
uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

if uploaded_file is not None:

    try:
        uploaded_file.seek(0)

        transaction = pd.read_csv(uploaded_file, sep=",", engine="python")

        # Remove target column if included
        transaction = transaction.drop(columns=["Class"], errors="ignore")

        expected_features = list(model.feature_names_in_)

        missing_features = [
            col for col in expected_features if col not in transaction.columns
        ]

        extra_features = [
            col for col in transaction.columns if col not in expected_features
        ]

        if missing_features:
            st.error(f"Missing features: {missing_features}")

        elif extra_features:
            st.error(f"Unexpected features: {extra_features}")

        elif len(transaction) != 1:
            st.error("Please upload exactly one transaction.")

        else:
            transaction = transaction[expected_features]

            transaction = transaction.apply(pd.to_numeric, errors="coerce")

            if transaction.isnull().any().any():
                st.error("CSV contains invalid or missing values.")

            else:
                if st.button("Check Transaction"):

                    prediction = model.predict(transaction)[0]

                    probability = model.predict_proba(transaction)[0][1]

                    st.subheader("Prediction Result")

                    if prediction == 1:
                        st.error("Fraudulent Transaction Detected!")
                    else:
                        st.success("Genuine Transaction")

                        st.metric("Fraud Probability", f"{probability * 100:.2f}%")

                        st.write("Transaction Details:")
                        st.dataframe(transaction)

    except pd.errors.ParserError as e:
        st.error(f"Invalid CSV format: {e}")

    except Exception as e:
        st.error(f"Error: {e}")
