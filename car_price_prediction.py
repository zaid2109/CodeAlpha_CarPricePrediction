import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('car data.csv')

# Display basic information about the dataset
print("Dataset Shape:", df.shape)
print("\nDataset Info:")
df.info()

print("\nFirst 5 rows:")
print(df.head())

print("\nStatistical Summary:")
print(df.describe())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check unique values in categorical columns
print("\nUnique values in categorical columns:")
print("Fuel_Type:", df['Fuel_Type'].unique())
print("Selling_type:", df['Selling_type'].unique())
print("Transmission:", df['Transmission'].unique())
print("Owner:", df['Owner'].unique())

# Feature Engineering
# Create car age feature
current_year = 2024
df['Car_Age'] = current_year - df['Year']

# Create brand name feature
df['Brand'] = df['Car_Name'].apply(lambda x: x.split()[0])

# Drop unnecessary columns
df = df.drop(['Car_Name'], axis=1)

# Encode categorical variables
label_encoders = {}
categorical_columns = ['Fuel_Type', 'Selling_type', 'Transmission', 'Brand']

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("\nDataset after preprocessing:")
print(df.head())

# Correlation analysis
plt.figure(figsize=(12, 8))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_matrix.png')
plt.show()

# Feature distribution plots
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
sns.histplot(df['Selling_Price'], kde=True, ax=axes[0, 0])
axes[0, 0].set_title('Selling Price Distribution')
sns.histplot(df['Present_Price'], kde=True, ax=axes[0, 1])
axes[0, 1].set_title('Present Price Distribution')
sns.histplot(df['Driven_kms'], kde=True, ax=axes[1, 0])
axes[1, 0].set_title('Kilometers Driven Distribution')
sns.histplot(df['Car_Age'], kde=True, ax=axes[1, 1])
axes[1, 1].set_title('Car Age Distribution')
plt.tight_layout()
plt.savefig('feature_distributions.png')
plt.show()

# Prepare data for modeling
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    if name == 'Linear Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    # Evaluate the model
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }
    
    print(f"{name} Results:")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R2 Score: {r2:.4f}")

# Plot actual vs predicted values
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Linear Regression
lr_model = models['Linear Regression']
lr_pred = lr_model.predict(X_test_scaled)
lr_r2 = results['Linear Regression']['R2']
lr_rmse = results['Linear Regression']['RMSE']
axes[0].scatter(y_test, lr_pred, alpha=0.6)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual Price')
axes[0].set_ylabel('Predicted Price')
axes[0].set_title(f'Linear Regression: Actual vs Predicted\nR² = {lr_r2:.2f}, RMSE = {lr_rmse:.2f}')
axes[0].grid(True)

# Random Forest
rf_model = models['Random Forest']
rf_pred = rf_model.predict(X_test)
rf_r2 = results['Random Forest']['R2']
rf_rmse = results['Random Forest']['RMSE']
axes[1].scatter(y_test, rf_pred, alpha=0.6)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1].set_xlabel('Actual Price')
axes[1].set_ylabel('Predicted Price')
axes[1].set_title(f'Random Forest: Actual vs Predicted\nR² = {rf_r2:.2f}, RMSE = {rf_rmse:.2f}')
axes[1].grid(True)

plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.show()

# Feature importance for Random Forest
feature_importance = rf_model.feature_importances_
feature_names = X.columns

plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importance, y=feature_names)
plt.title('Random Forest Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# Print comparison of models
print("\nModel Comparison:")
comparison_df = pd.DataFrame(results).T
print(comparison_df)

# Save the best model (Random Forest performed better)
import joblib
joblib.dump(rf_model, 'car_price_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')

print("\nModel saved as 'car_price_model.pkl'")
print("Scaler saved as 'scaler.pkl'")
print("Label encoders saved as 'label_encoders.pkl'")
