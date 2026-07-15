from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import re

app = Flask(__name__)

df = pd.read_csv('Car details v3.csv')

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

# Create seller type ranking
seller_ranking = {
    'Dealer': 1,
    'Individual': 2,
    'Trustmark Dealer': 3
}
df['seller_rank'] = df['seller_type'].map(seller_ranking)

# Build a mapping from brand to available models
brand_model_map = df.groupby('brand')['model'].unique().apply(list).to_dict()
# Convert any numpy arrays in the mapping to lists for JSON serialization
for k, v in brand_model_map.items():
    brand_model_map[k] = list(v)

# Select features for the model
features = ['brand', 'model', 'year', 'age', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'owner_rank', 'seller_rank', 'mileage_num', 'engine_num', 'max_power_num', 'power_to_engine_ratio', 'seats']
X = df[features].copy()
y = df['selling_price']

# Encode categorical variables
categorical_cols = ['brand', 'model', 'fuel', 'seller_type', 'transmission', 'owner']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# Train improved model
model = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10, min_samples_leaf=5, random_state=42)
model.fit(X, y)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None
    brands = sorted(df['brand'].dropna().unique())
    fuels = sorted(df['fuel'].dropna().unique())
    seller_types = sorted(df['seller_type'].dropna().unique())
    transmissions = sorted(df['transmission'].dropna().unique())
    owners = sorted(df['owner'].dropna().unique())
    brand_model_json = brand_model_map
    if request.method == 'POST':
        try:
            user_input = {
                'brand': request.form['brand'],
                'model': request.form['model'],
                'year': int(request.form['year']),
                'km_driven': int(request.form['km_driven']),
                'fuel': request.form['fuel'],
                'seller_type': request.form['seller_type'],
                'transmission': request.form['transmission'],
                'owner': request.form['owner'],
                'mileage_num': float(request.form['mileage_num']),
                'engine_num': float(request.form['engine_num']),
                'max_power_num': float(request.form['max_power_num']),
                'seats': int(request.form['seats'])
            }
            
            # Add engineered features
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
            
            base_prediction = model.predict(input_df)[0]
            
            # Apply drastic price adjustments based on factors
            price_multiplier = 1.0
            
            # Owner-based drastic adjustments
            if user_input['owner'] == 'First Owner':
                price_multiplier *= 1.0  # Base price
            elif user_input['owner'] == 'Second Owner':
                price_multiplier *= 0.65  # 35% reduction
            elif user_input['owner'] == 'Third Owner':
                price_multiplier *= 0.45  # 55% reduction
            elif user_input['owner'] == 'Fourth & Above Owner':
                price_multiplier *= 0.25  # 75% reduction
            
            # Seller type adjustments
            if user_input['seller_type'] == 'Dealer':
                price_multiplier *= 1.15  # 15% premium for dealer
            elif user_input['seller_type'] == 'Trustmark Dealer':
                price_multiplier *= 1.25  # 25% premium for trustmark dealer
            elif user_input['seller_type'] == 'Individual':
                price_multiplier *= 0.95  # 5% discount for individual
            
            # Age-based adjustments (older cars = cheaper)
            if user_input['age'] <= 2:
                price_multiplier *= 1.0  # New cars
            elif user_input['age'] <= 5:
                price_multiplier *= 0.85  # 5 years old
            elif user_input['age'] <= 10:
                price_multiplier *= 0.65  # 10 years old
            else:
                price_multiplier *= 0.45  # Very old cars
            
            # High mileage penalty
            if user_input['km_driven'] > 100000:
                price_multiplier *= 0.7  # 30% penalty for high mileage
            elif user_input['km_driven'] > 50000:
                price_multiplier *= 0.85  # 15% penalty for medium mileage
            
            # Fuel type adjustments
            if user_input['fuel'] == 'Diesel':
                price_multiplier *= 1.1  # 10% premium for diesel
            elif user_input['fuel'] == 'Petrol':
                price_multiplier *= 1.0  # Base for petrol
            elif user_input['fuel'] in ['CNG', 'LPG']:
                price_multiplier *= 0.8  # 20% discount for CNG/LPG
            
            # Transmission adjustments
            if user_input['transmission'] == 'Automatic':
                price_multiplier *= 1.2  # 20% premium for automatic
            elif user_input['transmission'] == 'Manual':
                price_multiplier *= 1.0  # Base for manual
            
            prediction = base_prediction * price_multiplier
        except Exception as e:
            error = str(e)
    return render_template('index.html', prediction=prediction, error=error, brands=brands, fuels=fuels, seller_types=seller_types, transmissions=transmissions, owners=owners, brand_model_json=brand_model_json)

if __name__ == '__main__':
    app.run(debug=True) 