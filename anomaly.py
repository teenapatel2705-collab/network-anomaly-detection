import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("network_data.csv")

# Select numerical features
features = data.select_dtypes(include=['int64', 'float64'])

# Normalize data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# Train model
model = IsolationForest(contamination=0.05)
data['anomaly'] = model.fit_predict(scaled_data)

# Convert output (-1 = anomaly, 1 = normal)
data['anomaly'] = data['anomaly'].map({1: 0, -1: 1})

# Save results
data.to_csv("output.csv", index=False)

print("✅ Anomaly Detection Completed!")
