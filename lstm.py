import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


# Load pivot table CSV

file_path = "final_pivot_table.csv"
df = pd.read_csv(file_path)

# Remove footer/header rows like "Total", blanks, or anything non-date
df = df[df["Date"].astype(str).str.contains(r"\d", na=False)]

# Convert to datetime safely
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Drop any rows that couldn't convert
df = df.dropna(subset=["Date"])

# Sort and set index
df = df.sort_values("Date").set_index("Date")

print("Loaded data with shape:", df.shape)


# Scale data (all items together)

scaler = MinMaxScaler()
scaled = scaler.fit_transform(df)
scaled_df = pd.DataFrame(scaled, index=df.index, columns=df.columns)


# Prepare sliding windows

WINDOW = 220
X, y = [], []

for i in range(len(scaled_df) - WINDOW):
    X.append(scaled_df.iloc[i:i+WINDOW].values)
    y.append(scaled_df.iloc[i+WINDOW].values)

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)


# Train/test split

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Test dates for plotting test set
test_dates = df.index[WINDOW + split : WINDOW + len(X)]


# Build simple LSTM model

model = Sequential([
    LSTM(128, activation="tanh", input_shape=(WINDOW, X.shape[2])),
    Dense(X.shape[2])
])

model.compile(optimizer="adam", loss="mse")
model.summary()


# Train model

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=16
)


# Plot training curves

plt.figure(figsize=(8,5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()


# Predict on test set

y_pred_scaled = model.predict(X_test)

# Invert normalization
y_pred = scaler.inverse_transform(y_pred_scaled)
y_test_real = scaler.inverse_transform(y_test)

# Build test results DataFrame
results = pd.DataFrame(y_test_real, index=test_dates, columns=df.columns)
pred_results = pd.DataFrame(y_pred, index=test_dates, columns=df.columns)


# Predict for entire dataset (for full timeline plotting)

all_X = np.array([scaled_df.iloc[i:i+WINDOW].values for i in range(len(scaled_df) - WINDOW)])
y_all_pred_scaled = model.predict(all_X)
y_all_pred = scaler.inverse_transform(y_all_pred_scaled)
all_dates = df.index[WINDOW:]  # first WINDOW rows don't have predictions
all_pred_df = pd.DataFrame(y_all_pred, index=all_dates, columns=df.columns)


# Plot Actual vs Predicted for Top 5 Items over full timeline

top5 = df.sum().sort_values(ascending=False).head(5).index

plt.figure(figsize=(14,7))
for item in top5:
    plt.plot(df.index, df[item], label=f"{item} Actual")
    plt.plot(all_pred_df.index, all_pred_df[item], linestyle="--", label=f"{item} Predicted")

plt.title("Actual vs Predicted for Top 5 Items (Full Timeline)")
plt.xlabel("Date")
plt.ylabel("Quantity")
plt.legend()
plt.show()