import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv("uber.csv")

print("First 5 rows")
print(df.head(5))

print("Dataset shape")
print(df.shape)

print("Column names")
print(df.columns.tolist())

print("Dataset Information")
print(df.info())

print("Missing values")
print(df.isnull().sum())

print("Summary")
print(df.describe())


if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

if "key" in df.columns:
    df.drop("key", axis=1, inplace=True)

print("Column names after removing unnecessary columns")
print(df.columns.tolist())

print("Missing values before cleaning")
print(df.isnull().sum())

print("Duplicate rows before cleaning")
print(df.duplicated().sum())

df = df.dropna()
df = df.drop_duplicates()

print("Missing values after cleaning")
print(df.isnull().sum())

print("Duplicate rows after cleaning")
print(df.duplicated().sum())

print("Data types")
print(df.dtypes)



df["pickup_datetime"] = pd.to_datetime(
    df["pickup_datetime"],
    errors="coerce"
)

df = df.dropna(subset=["pickup_datetime"])

df["Year"] = df["pickup_datetime"].dt.year
df["Month"] = df["pickup_datetime"].dt.month
df["Day"] = df["pickup_datetime"].dt.day
df["Hour"] = df["pickup_datetime"].dt.hour
df["Weekday"] = df["pickup_datetime"].dt.day_name()

print("First 5 rows after feature creation")
print(df.head())


def haversine(lat1, lon1, lat2, lon2):

    radius = 6371

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    c = 2 * np.arcsin(np.sqrt(a))

    return radius * c


df["Distance_km"] = haversine(
    df["pickup_latitude"],
    df["pickup_longitude"],
    df["dropoff_latitude"],
    df["dropoff_longitude"]
)

print("First 5 distances")
print(df[["fare_amount", "Distance_km"]].head())


df = df[df["fare_amount"] > 0]
df = df[df["Distance_km"] > 0]
df = df[df["Distance_km"] <= 100]
df = df[df["passenger_count"] > 0]

print("Dataset shape after cleaning")
print(df.shape)


print("K-MEANS CLUSTERING WITH ELBOW METHOD")

features = df[
    [
        "fare_amount",
        "Distance_km",
        "passenger_count"
    ]
].copy()

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)


evaluation_size = min(5000, len(df))

evaluation_features = scaled_features[
    np.random.RandomState(42).choice(
        len(scaled_features),
        evaluation_size,
        replace=False
    )
]

k_values = range(2, min(8, evaluation_size))

inertias = []
silhouette_scores = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(evaluation_features)

    inertias.append(model.inertia_)

    silhouette_scores.append(
        silhouette_score(evaluation_features, labels)
    )


evaluation_df = pd.DataFrame({
    "K": list(k_values),
    "Inertia": inertias,
    "Silhouette Score": silhouette_scores
})

print("\nElbow and Silhouette Evaluation")
print(evaluation_df)


best_k = int(
    evaluation_df.loc[
        evaluation_df["Silhouette Score"].idxmax(),
        "K"
    ]
)

print(f"Selected K: {best_k}")


plt.figure(figsize=(8, 5))

plt.plot(
    evaluation_df["K"],
    evaluation_df["Inertia"],
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia / WCSS")
plt.xticks(list(k_values))
plt.grid(True, alpha=0.3)

plt.show()


plt.figure(figsize=(8, 5))

plt.plot(
    evaluation_df["K"],
    evaluation_df["Silhouette Score"],
    marker="o"
)

plt.title("Silhouette Score for Different K Values")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True, alpha=0.3)

plt.show()


kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(scaled_features)

print("K-Means clustering completed")

print("\nCluster counts")
print(df["Cluster"].value_counts().sort_index())


cluster_summary = df.groupby("Cluster")[
    [
        "fare_amount",
        "Distance_km",
        "passenger_count"
    ]
].mean()

print("\nCluster Summary")
print(cluster_summary)


cluster_centers = scaler.inverse_transform(
    kmeans.cluster_centers_
)

cluster_centers_df = pd.DataFrame(
    cluster_centers,
    columns=[
        "fare_amount",
        "Distance_km",
        "passenger_count"
    ]
)

print("\nCluster Centers")
print(cluster_centers_df)


plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x="Distance_km",
    y="fare_amount",
    hue="Cluster",
    palette="viridis",
    alpha=0.6
)

plt.title("K-Means Clustering of Uber Trips")
plt.xlabel("Distance (km)")
plt.ylabel("Fare Amount")
plt.legend(title="Cluster")

plt.show()


plt.figure(figsize=(8, 5))

sns.countplot(
    x="Cluster",
    data=df
)

plt.title("Number of Trips in Each Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Trips")

plt.show()


plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Distance_km",
    y="fare_amount",
    hue="Cluster",
    palette="viridis",
    alpha=0.5
)

plt.title("Uber Trip Segmentation using K-Means")
plt.xlabel("Trip Distance (km)")
plt.ylabel("Fare Amount")
plt.legend(title="Cluster")

plt.show()


plt.figure(figsize=(8, 5))

sns.histplot(
    df["fare_amount"],
    bins=30,
    kde=True
)

plt.title("Distribution of Uber Fare Amount")
plt.xlabel("Fare Amount")
plt.ylabel("Number of Trips")

plt.show()


plt.figure(figsize=(10, 5))

sns.countplot(
    x=df["Hour"]
)

plt.title("Trips per Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Trips")

plt.show()


plt.figure(figsize=(8, 5))

sns.countplot(
    x=df["passenger_count"]
)

plt.title("Passenger Count Distribution")
plt.xlabel("Number of Passengers")
plt.ylabel("Trips")

plt.show()


plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=df["Distance_km"],
    y=df["fare_amount"],
    alpha=0.5
)

plt.title("Fare Amount vs Distance")
plt.xlabel("Distance (km)")
plt.ylabel("Fare Amount")

plt.show()


plt.figure(figsize=(10, 5))

sns.countplot(
    x="Weekday",
    data=df,
    order=[
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]
)

plt.title("Trips by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Number of Trips")

plt.show()


plt.figure(figsize=(10, 5))

sns.countplot(
    x="Month",
    data=df
)

plt.title("Trips by Month")
plt.xlabel("Month")
plt.ylabel("Number of Trips")

plt.show()


plt.figure(figsize=(10, 5))

sns.barplot(
    x="Hour",
    y="fare_amount",
    data=df
)

plt.title("Average Fare by Hour")
plt.xlabel("Hour")
plt.ylabel("Average Fare")

plt.show()


plt.figure(figsize=(10, 8))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()


top_fares = df.nlargest(10, "fare_amount")

plt.figure(figsize=(10, 5))

sns.barplot(
    x=top_fares.index,
    y=top_fares["fare_amount"]
)

plt.title("Top 10 Highest Fare Trips")
plt.xlabel("Trip Index")
plt.ylabel("Fare Amount")

plt.show()


plt.figure(figsize=(8, 5))

sns.histplot(
    df["Distance_km"],
    bins=40,
    kde=True
)

plt.title("Trip Distance Distribution")
plt.xlabel("Distance (km)")
plt.ylabel("Number of Trips")

plt.show()


print("FINAL DATASET")

print(df.head())

print("\nFinal dataset shape")
print(df.shape)

print("\nFinal columns")
print(df.columns.tolist())

print("\nCluster information")
print(df["Cluster"].value_counts().sort_index())


print("\nRANDOM FOREST REGRESSOR - FARE PREDICTION")

regression_features = [
    "Distance_km",
    "passenger_count",
    "Hour",
    "Month",
    "Year"
]

model_df = df[
    regression_features + ["fare_amount"]
].replace(
    [np.inf, -np.inf],
    np.nan
).dropna()


X = model_df[regression_features]

y = model_df["fare_amount"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    min_samples_leaf=2
)


rf_model.fit(X_train, y_train)


y_pred = rf_model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)


print("\nRandom Forest Model Performance")

print(f"MAE: {mae:.3f}")

print(f"RMSE: {rmse:.3f}")

print(f"R2 Score: {r2:.3f}")

print("\nSample Actual vs Predicted Fares")

print(
    pd.DataFrame({
        "Actual Fare": y_test.head(10).values,
        "Predicted Fare": y_pred[:10]
    })
)