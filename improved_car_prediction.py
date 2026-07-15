import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import re
import matplotlib.pyplot as plt
import seaborn as sns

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

# Extract brand and model
df['brand'] = df['name'].apply(lambda x: str(x).split()[0].strip() if pd.notnull(x) else '')
df['model'] = df['name'].apply(lambda x: ' '.join(str(x).split()[1:]).strip() if pd.notnull(x) and len(str(x).split()) > 1 else '')

# Drop rows with missing essential data
df = df.dropna(subset=['selling_price', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'mileage_num', 'engine_num', 'max_power_num', 'seats'])

# Feature Engineering
df['age'] = 2024 - df['year']  # Car age
df['power_to_engine_ratio'] = df['max_power_num'] / (df['engine_num'] + 1)  # Power efficiency

# Create owner ranking (1st owner = 1, 2nd owner = 2, etc.)
owner_ranking = {
    'First Owner': 1,
    'Second Owner': 2, 
    'Third Owner': 3,
    'Fourth & Above Owner': 4
}
df['owner_rank'] = df['owner'].map(owner_ranking)

# Create seller type ranking (Dealer = 1, Individual = 2, Trustmark Dealer = 3)
seller_ranking = {
    'Dealer': 1,
    'Individual': 2,
    'Trustmark Dealer': 3
}
df['seller_rank'] = df['seller_type'].map(seller_ranking)

# Select features for the model
features = ['brand', 'model', 'year', 'age', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'owner_rank', 'seller_rank', 'mileage_num', 'engine_num', 'max_power_num', 'power_to_engine_ratio', 'seats']
X = df[features].copy()
y = df['selling_price']

# Encode categorical variables
categorical_cols = ['brand', 'model', 'fuel', 'seller_type', 'transmission', 'owner']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Use only Random Forest with better parameters
model = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10, min_samples_leaf=5, random_state=42)

print("Training Improved Model...")
print("-" * 50)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Model Performance:")
print(f"  Test R²: {r2:.3f}")
print(f"  MAE: ₹{mae:,.0f}")
print(f"  RMSE: ₹{rmse:,.0f}")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Analyze owner impact on price
print("\nAverage Price by Owner:")
owner_avg = df.groupby('owner')['selling_price'].agg(['mean', 'count']).round(0)
print(owner_avg)

# User input prediction function
def predict_price_improved(user_input):
    # Add engineered features to user_input first
    user_input['age'] = 2024 - user_input['year']
    user_input['power_to_engine_ratio'] = user_input['max_power_num'] / (user_input['engine_num'] + 1)
    user_input['owner_rank'] = owner_ranking[user_input['owner']]
    user_input['seller_rank'] = seller_ranking[user_input['seller_type']]
    
    # Create input DataFrame with features in exact same order as training
    input_data = []
    for feature in features:
        input_data.append(user_input[feature])
    
    input_df = pd.DataFrame([input_data], columns=features)
    
    # Encode categorical variables
    for col in categorical_cols:
        input_df[col] = label_encoders[col].transform(input_df[col])
    
    prediction = model.predict(input_df)[0]
    return prediction

# Example usage
if __name__ == "__main__":
    print("\n" + "="*60)
    print("EXAMPLE PREDICTIONS")
    print("="*60)
    
    # Test cases with different owners
    test_cases = [
        {
            'name': 'First Owner Car',
            'brand': 'Maruti',
            'model': 'Swift VXI',
            'year': 2019,
            'km_driven': 30000,
            'fuel': 'Petrol',
            'seller_type': 'Individual',
            'transmission': 'Manual',
            'owner': 'First Owner',
            'mileage_num': 21.0,
            'engine_num': 1197.0,
            'max_power_num': 81.8,
            'seats': 5
        },
        {
            'name': 'Fourth Owner Car',
            'brand': 'Maruti',
            'model': 'Swift VXI',
            'year': 2019,
            'km_driven': 30000,
            'fuel': 'Petrol',
            'seller_type': 'Individual',
            'transmission': 'Manual',
            'owner': 'Fourth & Above Owner',
            'mileage_num': 21.0,
            'engine_num': 1197.0,
            'max_power_num': 81.8,
            'seats': 5
        }
    ]
    
    for test_case in test_cases:
        predicted_price = predict_price_improved(test_case)
        print(f"\n{test_case['name']}:")
        print(f"  Owner: {test_case['owner']}")
        print(f"  Predicted Price: ₹{predicted_price:,.0f}") 