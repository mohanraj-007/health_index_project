import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import numpy as np

df = pd.read_csv("tyre_health_dataset.csv")

features = ['TKPH','Pressure','TreadDepth','AgeMonths','RoadCondition','InternalTemp','NumRepairs']
X = df[features]
y = df['HealthIndex']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = joblib.load("tyre_health_model.pkl")
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("MSE:", mse)
print("R2 Score:", r2)
