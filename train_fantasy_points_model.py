import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, r2_score
import joblib

# Load normalized features
df = pd.read_csv('data/player_match_features_normalized.csv')

# Select features and target
target_col = 'fantasy_points_norm'
feature_cols = [col for col in df.columns if col.endswith('_norm') and col != target_col]
X = df[feature_cols]
y = df[target_col]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'RMSE: {rmse:.4f}')
print(f'R2: {r2:.4f}')

# Save the trained model
joblib.dump(model, 'fantasy_points_regressor.pkl')
print('Model saved as fantasy_points_regressor.pkl') 