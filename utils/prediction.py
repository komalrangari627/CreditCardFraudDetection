
import joblib
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "fraud_model.pkl"
)

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "fraud_model.pkl not found. "
            "Please train the model first."
        )

    model = joblib.load(MODEL_PATH)

    return model
