import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from keras.models import load_model
from alpha_vantage.timeseries import TimeSeries
from sklearn.preprocessing import MinMaxScaler

# Alpha Vantage API Key
API_KEY = "FXZR9P0CA180UPAH"

def get_stock_data(stock):
    ts = TimeSeries(key=API_KEY, output_format='pandas')
    data, _ = ts.get_daily(symbol=stock, outputsize='full')
    data = data[['1. open', '2. high', '3. low', '4. close']].iloc[::-1]  # Reverse order (oldest first)
    data.columns = ['Open', 'High', 'Low', 'Close']  # Rename columns
    return data

# Load the trained model
model = load_model('/content/Stock_Predictions_Model.keras')

# Streamlit UI
st.header('Stock Market Predictor')
stock = st.text_input('Enter Stock Symbol', 'NVDA')

# Fetch Stock Data
data = get_stock_data(stock)

# Display Open, High, Low, Close Data
st.subheader('Stock Price Data (Open, High, Low, Close)')
st.write(data.tail(10))  # Show last 10 rows

# Prepare Data for Prediction
data_train = data[['Close']][:int(len(data) * 0.80)]
data_test = data[['Close']][int(len(data) * 0.80):]

scaler = MinMaxScaler(feature_range=(0,1))
scaler.fit(data_train)  # Fit only on training data
data_test_scaled = scaler.transform(data_test)

# Use last 100 days of training data for continuity
past_100_days_scaled = scaler.transform(data_train.tail(100))
data_test_scaled = np.concatenate((past_100_days_scaled, data_test_scaled))

# Moving Averages
st.subheader('Price vs MA50')
ma_50_days = data['Close'].rolling(50).mean()
fig1 = plt.figure(figsize=(8,6))
plt.plot(ma_50_days, 'r', label='MA 50')
plt.plot(data['Close'], 'g', label='Close Price')
plt.legend()
st.pyplot(fig1)

st.subheader('Price vs MA50 vs MA100')
ma_100_days = data['Close'].rolling(100).mean()
fig2 = plt.figure(figsize=(8,6))
plt.plot(ma_50_days, 'r', label='MA 50')
plt.plot(ma_100_days, 'b', label='MA 100')
plt.plot(data['Close'], 'g', label='Close Price')
plt.legend()
st.pyplot(fig2)

st.subheader('Price vs MA100 vs MA200')
ma_200_days = data['Close'].rolling(200).mean()
fig3 = plt.figure(figsize=(8,6))
plt.plot(ma_100_days, 'r', label='MA 100')
plt.plot(ma_200_days, 'b', label='MA 200')
plt.plot(data['Close'], 'g', label='Close Price')
plt.legend()
st.pyplot(fig3)

# Prepare Data for LSTM Model
x, y = [], []
for i in range(100, data_test_scaled.shape[0]):
    x.append(data_test_scaled[i-100:i])
    y.append(data_test_scaled[i, 0])

x, y = np.array(x), np.array(y)

# Predict
predict = model.predict(x)

# Rescale to original values
predict = scaler.inverse_transform(predict)
y = scaler.inverse_transform(y.reshape(-1, 1))

# Plot Predictions
st.subheader('Original Price vs Predicted Price')
fig4 = plt.figure(figsize=(8,6))
plt.plot(y, 'r', label='Original Price')
plt.plot(predict, 'g', label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
st.pyplot(fig4)

# Compute MAPE and Accuracy
actual_values = data['Close'][-len(predict):].reset_index(drop=True)
predicted_values = pd.Series(predict.flatten()[:len(actual_values)]).reset_index(drop=True)

valid_mask = actual_values != 0  # Avoid division by zero

mape = np.mean(np.abs((actual_values[valid_mask] - predicted_values[valid_mask]) / actual_values[valid_mask])) * 100
accuracy = 100 - mape

# Display Model Performance
st.subheader('Model Performance')
st.write(f"MAPE: {mape:.2f}%")
st.write(f"Model Accuracy: {accuracy:.2f}%")
