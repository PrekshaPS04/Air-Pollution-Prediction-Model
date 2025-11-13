
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder


data = pd.read_csv('air_pollution_data.csv')

print(" Dataset Loaded Successfully!")
print("Shape:", data.shape)
print("\nSample data:")
print(data.head())


print("\nMissing values per column:")
print(data.isnull().sum())


data = data.dropna(subset=['pm2.5'])
data = data.fillna(method='ffill')


le = LabelEncoder()
if 'cbwd' in data.columns:
    data['cbwd'] = le.fit_transform(data['cbwd'])


features = ['DEWP', 'TEMP', 'PRES', 'cbwd', 'Iws', 'Is', 'Ir']
target = 'pm2.5'


X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n Model Evaluation Metrics:")
print("R² Score:", round(r2, 3))
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))



plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.5)
plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.title("Actual vs Predicted Air Pollution Levels")
plt.show()


plt.figure(figsize=(8,5))
importances = pd.Series(model.feature_importances_, index=features)
importances.sort_values(ascending=True).plot.barh()
plt.title("Feature Importance in PM2.5 Prediction")
plt.show()


sample = [[-3, 25, 1010, 1, 3, 0, 0]]  # DEWP, TEMP, PRES, cbwd, Iws, Is, Ir
pred_pm25 = model.predict(sample)[0]
print(f"\nPredicted PM2.5 level for given conditions: {pred_pm25:.2f}")

# Health classification
if pred_pm25 <= 50:
    status = "Good "
elif pred_pm25 <= 100:
    status = "Moderate "
elif pred_pm25 <= 150:
    status = "Unhealthy for Sensitive Groups "
elif pred_pm25 <= 200:
    status = "Unhealthy "
elif pred_pm25 <= 300:
    status = "Very Unhealthy "
else:
    status = "Hazardous "

print("Air Quality Status:", status)
