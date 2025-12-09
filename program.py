import h2o
import pandas as pd

# Start H2O
h2o.init()

# Load MOJO model (KEEP ZIP AS-IS)
model = h2o.import_mojo(
    "Prediction_Model.zip"
)

# Example input — values MUST MATCH training columns
data = pd.DataFrame([{
    "Strike Hold_SEC": 1260,      # seconds
    "Strike time_SEC": 18240 ,      # seconds
    "Boiling time_SEC": 15420,     # seconds
    "1st Boil Bx": 84.45,
    "2nd Boil Bx": 92.37,
    "Bx Disch": 92.91,
    "Graining_SEC": 1080
    
}])

# Convert to H2OFrame
hf = h2o.H2OFrame(data)

# Predict Duration_SEC
pred = model.predict(hf)

print(pred)
