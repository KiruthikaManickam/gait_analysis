from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import requests

# -----------------------------
# ThingSpeak channel details
# -----------------------------
CHANNEL_ID = "3167607"
READ_API_KEY = "N8JH28FBRMJZ04EJ"
WRITE_API_KEY = "49QUDH5L9RFKQENQ"
THINGSPEAK_WRITE_URL = f"https://api.thingspeak.com/update?api_key={WRITE_API_KEY}"

# -----------------------------
# Load the trained model
# -----------------------------
with open("random_forest_model.pkl", "rb") as f:
    clf = pickle.load(f)

# -----------------------------
# Define request schema
# -----------------------------
class Features(BaseModel):
    field1: str
    field2: str
    field3: str
    field4: str

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="RandomForest Classifier API")

# -----------------------------
# Helper functions
# -----------------------------
def parse_fields(field_str: str):
    return list(map(float, field_str.split(',')))

def get_latest_data():
    url = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json?api_key={READ_API_KEY}&results=1"
    response = requests.get(url)
    if response.status_code == 200:
        feeds = response.json().get("feeds", [])
        if feeds:
            return feeds[10]  # last entry
    return None

# -----------------------------
# Prediction endpoint (manual POST)
# -----------------------------
@app.post("/predict")
def predict(features: Features):
    f1 = parse_fields(features.field1)
    f2 = parse_fields(features.field2)
    f3 = parse_fields(features.field3)
    f4 = parse_fields(features.field4)

    X_input = np.array(f1 + f2 + f3 + f4).reshape(1, -1)
    prediction = clf.predict(X_input)[0]
    label = "normal" if prediction == 0 else "abnormal"

    return {
        "prediction": int(prediction),
        "label": label,
        "channel_id": CHANNEL_ID,
        "read_api_key": READ_API_KEY
    }

# -----------------------------
# Prediction endpoint (ThingSpeak GET)
# -----------------------------
@app.get("/predict")
def predict_from_thingspeak():
    latest = get_latest_data()
    if not latest:
        return {"status": "error", "message": "No data found from ThingSpeak"}

    try:
        f1 = parse_fields(latest["field1"])
        f2 = parse_fields(latest["field2"])
        f3 = parse_fields(latest["field3"])
        f4 = parse_fields(latest["field4"])
    except Exception as e:
        return {"status": "error", "message": f"Invalid data format: {e}"}

    X_input = np.array(f1 + f2 + f3 + f4).reshape(1, -1)
    prediction = clf.predict(X_input)[0]
    label = "normal" if prediction == 0 else "abnormal"

    return {
        "prediction": int(prediction),
        "label": label,
        "channel_id": CHANNEL_ID,
        "read_api_key": READ_API_KEY
    }

# -----------------------------
# Write prediction to ThingSpeak
# -----------------------------
@app.post("/write")
def write_prediction(features: Features):
    f1 = parse_fields(features.field1)
    f2 = parse_fields(features.field2)
    f3 = parse_fields(features.field3)
    f4 = parse_fields(features.field4)

    X_input = np.array(f1 + f2 + f3 + f4).reshape(1, -1)
    prediction = clf.predict(X_input)[0]
    label = "normal" if prediction == 0 else "abnormal"

    # Send prediction to ThingSpeak (field1 = prediction, field2 = label)
    response = requests.get(
        THINGSPEAK_WRITE_URL,
        params={"field1": int(prediction), "field2": label}
    )

    if response.status_code == 200:
        return {"status": "success", "prediction": int(prediction), "label": label}
    else:
        return {"status": "error", "message": response.text}

