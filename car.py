import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load the Dataset
# Ensure the file is named 'car_data.csv' in your folder
try:
    df = pd.read_csv('car_data.csv')
except FileNotFoundError:
    print("Error: 'car_data.csv' not found. Please download the dataset and rename it.")
    exit()

# 2. Data Preprocessing
print("First 5 rows of data:\n", df.head())

# Select relevant features for prediction
# We drop 'Car_Name' as it's text and has too many unique values to be useful for this simple model
features = ['Year', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']
target = 'Selling_Price'

X = df[features]
y = df[target]

# Convert Categorical Data to Numbers (Encoding)
# This is CRITICAL for machine learning
# Fuel_Type: Petrol/Diesel/CNG -> 0/1/2 etc.
X = pd.get_dummies(X, drop_first=True)

print("\nFeatures after encoding:\n", X.columns)

# Split into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Model Training (Random Forest)
# Random Forest is great for complex data like prices
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluation
y_pred = model.predict(X_test)

# Calculate R-squared (Accuracy Score for Regression)
r2 = r2_score(y_test, y_pred)
print(f"\nModel Accuracy (R² Score): {r2 * 100:.2f}%")

# 5. Visualization: Actual vs Predicted Price
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2) # Perfect prediction line
plt.xlabel('Actual Selling Price')
plt.ylabel('Predicted Selling Price')
plt.title('Actual vs Predicted Car Prices')
plt.show()

# 6. Test on a specific example
# Let's predict the price of a car from the test set
sample_car = X_test.iloc[0]
predicted_price = model.predict([sample_car])
print(f"\nExample Prediction:\nActual Price: {y_test.iloc[0]}\nPredicted Price: {predicted_price[0]:.2f}")