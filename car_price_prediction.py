import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import re

# Load dataset
df = pd.read_csv('Car details v3.csv')

# Data Cleaning Functions
def extract_number(text):
    if pd.isnull(text):
        return np.nan
    match = re.search(r"[\d.]+", str(text).replace(',', ''))
    return float(match.group()) if match else np.nan

def extract_bhp(text):
    if pd.isnull(text):
        return np.nan
    match = re.search(r"[\d.]+", str(text))
    return float(match.group()) if match else np.nan

# Preprocessing
df['mileage_num'] = df['mileage'].apply(extract_number)
df['engine_num'] = df['engine'].apply(extract_number)
df['max_power_num'] = df['max_power'].apply(extract_bhp)

# Drop rows with missing target or essential features
df = df.dropna(subset=['selling_price', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'mileage_num', 'engine_num', 'max_power_num', 'seats'])

# Select features for the model
features = ['year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'mileage_num', 'engine_num', 'max_power_num', 'seats']
X = df[features]
y = df['selling_price']

# Encode categorical variables
for col in ['fuel', 'seller_type', 'transmission', 'owner']:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.2f}")

# User input prediction function
def predict_price(user_input):
    # user_input: dict with keys matching features
    input_df = pd.DataFrame([user_input])
    for col in ['fuel', 'seller_type', 'transmission', 'owner']:
        le = LabelEncoder()
        le.fit(df[col])
        input_df[col] = le.transform(input_df[col])
    return model.predict(input_df)[0]

# Example usage
if __name__ == "__main__":
    print("Enter car details to predict the price:")
    year = int(input("Year (e.g., 2017): "))
    km_driven = int(input("Kilometers Driven (e.g., 30000): "))
    fuel = input("Fuel (Petrol/Diesel/CNG/LPG/Electric): ")
    seller_type = input("Seller Type (Individual/Dealer/Trustmark Dealer): ")
    transmission = input("Transmission (Manual/Automatic): ")
    owner = input("Owner (First Owner/Second Owner/Third Owner/Fourth & Above Owner): ")
    mileage_num = float(input("Mileage (e.g., 21.0 for 21.0 kmpl): "))
    engine_num = float(input("Engine (e.g., 1197 for 1197 CC): "))
    max_power_num = float(input("Max Power (e.g., 81.8 for 81.8 bhp): "))
    seats = int(input("Seats (e.g., 5): "))

    user_input = {
        'year': year,
        'km_driven': km_driven,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'mileage_num': mileage_num,
        'engine_num': engine_num,
        'max_power_num': max_power_num,
        'seats': seats
    }
    predicted_price = predict_price(user_input)
    print(f"\nPredicted Car Price: ₹{predicted_price:.0f}") 