import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("taxi_trips.csv")

# Trip ID
if "trip_id" in df.columns:
    df = df.drop("trip_id", axis=1)

# Datetime handling
df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])

df["hour"] = df["pickup_datetime"].dt.hour
df["weekday"] = df["pickup_datetime"].dt.dayofweek
df["month"] = df["pickup_datetime"].dt.month

df = df.drop("pickup_datetime", axis=1)

# Missing value handling
df["trip_duration_min"] = df["trip_duration_min"].fillna(df["trip_duration_min"].median())

# Features & target
X = df.drop("fare_amount", axis=1)
y = df["fare_amount"]

cat_cols = ["pickup_zone", "vehicle_type", "payment_method"]
num_cols = ["passenger_count", "trip_distance_km", "trip_duration_min", "hour", "weekday", "month"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train)

print("Model Score:", pipeline.score(X_test, y_test))

pickle.dump(pipeline, open("model.pkl", "wb"))

print("Model saved successfully!")
print(type(model))