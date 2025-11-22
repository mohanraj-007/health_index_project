import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

df = pd.read_csv("tyre_health_dataset.csv")
features = ['TKPH','Pressure','TreadDepth','AgeMonths','RoadCondition','InternalTemp','NumRepairs']
X = df[features]
y = df['HealthIndex']

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, "tyre_health_model.pkl")
print("Regression model trained and saved!")
