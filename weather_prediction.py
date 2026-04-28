import pandas as pd
import numpy as np
from hmmlearn import hmm

# Load dataset
data = pd.read_csv("weather.csv")

# Select numeric columns only
data = data.select_dtypes(include=[np.number])

# Remove missing values
data = data.dropna()

# Convert to numpy array
X = data.values

# Create Hidden Markov Model
model = hmm.GaussianHMM(n_components=4, covariance_type="diag", n_iter=100)

# Train model
model.fit(X)

# Predict hidden states
hidden_states = model.predict(X)

# Display output
print("Weather Prediction Using Hidden Markov Model")
print("--------------------------------------------")
print("Predicted Hidden Weather States:")
print(hidden_states[:20])
print("Model training completed successfully.")