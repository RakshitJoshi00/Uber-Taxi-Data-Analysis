import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


st.set_page_config(
    page_title="Uber Taxi Analytics",
    page_icon="🚖",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data(show_spinner="Loading data...")
def load_data():
    df = pd.read_csv("uber.csv")


    if "key" in df.columns:
        df.drop("key", axis=1, inplace=True)

    if "Unnamed: 0" in df.columns:
        df.drop("Unnamed: 0", axis=1, inplace=True)

    df.dropna(inplace=True)

    df.drop_duplicates(inplace=True)


    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"],
        errors="coerce"
    )

    df.dropna(
        subset=["pickup_datetime"],
        inplace=True
    )

    df["Year"] = df["pickup_datetime"].dt.year

    df["Month"] = df["pickup_datetime"].dt.month

    df["Day"] = df["pickup_datetime"].dt.day

    df["Hour"] = df["pickup_datetime"].dt.hour

    df["Weekday"] = df["pickup_datetime"].dt.day_name()


    R = 6371

    lat1 = np.radians(df["pickup_latitude"])

    lat2 = np.radians(df["dropoff_latitude"])

    lon1 = np.radians(df["pickup_longitude"])

    lon2 = np.radians(df["dropoff_longitude"])

    dlat = lat2 - lat1

    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    c = 2 * np.arctan2(
        np.sqrt(a),
        np.sqrt(1 - a)
    )

    df["Distance_km"] = R * c


    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    df.dropna(inplace=True)

    df = df[
        (df["fare_amount"] > 0)
        & (df["Distance_km"] > 0)
        & (df["Distance_km"] <= 100)
        & (df["passenger_count"] > 0)
    ]
    return df


df = load_data()


st.sidebar.title("🚖 Uber Taxi Analytics")

page = st.sidebar.radio(
    "Select Page",
    [
        "📊 Overview & Analysis",
        "🤖 ML & Insights",
        "💰 Fare Prediction"
    ]
)


years = sorted(df["Year"].unique())

months = sorted(df["Month"].unique())

selected_year = st.sidebar.selectbox(
    "Select Year",
    ["All"] + [str(y) for y in years]
)

selected_month = st.sidebar.selectbox(
    "Select Month",
    ["All"] + [str(m) for m in months]
)


filtered_df = df.copy()

if selected_year != "All":

    filtered_df = filtered_df[
        filtered_df["Year"] == int(selected_year)
    ]


if selected_month != "All":

    filtered_df = filtered_df[
        filtered_df["Month"] == int(selected_month)
    ]


if filtered_df.empty:

    st.warning(
        "No data available for the selected filters."
    )

    st.stop()


if page == "📊 Overview & Analysis":

    st.title("🚖 Uber Taxi Analytics")

    st.caption(
        "Interactive analysis of Uber taxi trip data"
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Total Trips",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Average Fare",
        f"${filtered_df['fare_amount'].mean():.2f}"
    )

    col3.metric(
        "Average Distance",
        f"{filtered_df['Distance_km'].mean():.2f} km"
    )

    col4.metric(
        "Avg Passengers",
        f"{filtered_df['passenger_count'].mean():.2f}"
    )

    col5.metric(
        "Maximum Fare",
        f"${filtered_df['fare_amount'].max():.2f}"
    )


    st.divider()


    st.subheader("📋 Dataset Preview")

    st.dataframe(
        filtered_df.head(10),
        width="stretch"
    )


    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🕐 Trips by Hour")

        hourly = (
            filtered_df["Hour"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.plot(
            hourly.index,
            hourly.values,
            marker="o"
        )

        ax.set_xlabel("Hour")

        ax.set_ylabel("Trips")

        ax.set_xticks(range(0, 24))

        ax.grid(True, alpha=0.3)

        st.pyplot(fig)

        plt.close(fig)


    with col2:

        st.subheader("💰 Fare Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(
            filtered_df["fare_amount"],
            bins=40
        )

        ax.set_xlabel("Fare Amount")

        ax.set_ylabel("Frequency")

        st.pyplot(fig)

        plt.close(fig)


    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📅 Trips by Weekday")

        weekday_order = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

        weekday = (
            filtered_df["Weekday"]
            .value_counts()
            .reindex(weekday_order)
            .fillna(0)
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            weekday.index,
            weekday.values
        )

        ax.set_xlabel("Weekday")

        ax.set_ylabel("Trips")

        ax.tick_params(
            axis="x",
            rotation=30
        )

        st.pyplot(fig)

        plt.close(fig)


    with col2:

        st.subheader("📆 Trips by Month")

        monthly = (
            filtered_df["Month"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            monthly.index,
            monthly.values
        )

        ax.set_xlabel("Month")

        ax.set_ylabel("Trips")

        ax.set_xticks(range(1, 13))

        st.pyplot(fig)

        plt.close(fig)


    col1, col2 = st.columns(2)

    with col1:

        st.subheader("💵 Fare vs Distance")

        sample_df = filtered_df.sample(
            min(5000, len(filtered_df)),
            random_state=42
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.scatter(
            sample_df["Distance_km"],
            sample_df["fare_amount"],
            alpha=0.4
        )

        ax.set_xlabel("Distance (km)")

        ax.set_ylabel("Fare Amount")

        st.pyplot(fig)

        plt.close(fig)


    with col2:

        st.subheader("👥 Passenger Count")

        passengers = (
            filtered_df["passenger_count"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            passengers.index.astype(str),
            passengers.values
        )

        ax.set_xlabel("Passengers")

        ax.set_ylabel("Trips")

        st.pyplot(fig)

        plt.close(fig)


    col1, col2 = st.columns(2)

    with col1:

        st.subheader("⏰ Average Fare by Hour")

        avg_fare_hour = (
            filtered_df
            .groupby("Hour")["fare_amount"]
            .mean()
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.plot(
            avg_fare_hour.index,
            avg_fare_hour.values,
            marker="o"
        )

        ax.set_xlabel("Hour")

        ax.set_ylabel("Average Fare")

        ax.set_xticks(range(0, 24))

        ax.grid(True, alpha=0.3)

        st.pyplot(fig)

        plt.close(fig)


    with col2:

        st.subheader("📏 Distance Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(
            filtered_df["Distance_km"],
            bins=40
        )

        ax.set_xlabel("Distance (km)")

        ax.set_ylabel("Frequency")

        st.pyplot(fig)

        plt.close(fig)


elif page == "🤖 ML & Insights":

    st.title("🤖 Machine Learning & Insights")

    st.caption(
        "K-Means clustering of Uber trips"
    )

    st.subheader("🔵 K-Means Clustering")


    ml_df = filtered_df[
        [
            "Distance_km",
            "fare_amount",
            "passenger_count"
        ]
    ].copy()

    ml_df = ml_df.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()


    if len(ml_df) >= 4:

        sample_size = min(5000, len(ml_df))

        cluster_df = ml_df.sample(
            sample_size,
            random_state=42
        ).copy()


        features = cluster_df[
            [
                "Distance_km",
                "fare_amount",
                "passenger_count"
            ]
        ]


        scaler = StandardScaler()

        scaled_features = scaler.fit_transform(
            features
        )


        st.subheader(
            "📉 Elbow Method and Silhouette Score"
        )

        k_values = list(
            range(2, min(8, len(cluster_df)))
        )

        inertias = []

        silhouette_scores = []


        for k in k_values:

            temp_model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10
            )

            temp_labels = temp_model.fit_predict(
                scaled_features
            )

            inertias.append(
                temp_model.inertia_
            )

            silhouette_scores.append(
                silhouette_score(
                    scaled_features,
                    temp_labels
                )
            )


        evaluation_df = pd.DataFrame({

            "Number of Clusters (K)": k_values,

            "Inertia": inertias,

            "Silhouette Score": silhouette_scores

        })


        st.dataframe(
            evaluation_df.round(4),
            width="stretch"
        )


        col_a, col_b = st.columns(2)

        with col_a:

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.plot(
                k_values,
                inertias,
                marker="o"
            )

            ax.set_title("Elbow Method")

            ax.set_xlabel("K")

            ax.set_ylabel("Inertia / WCSS")

            ax.grid(True, alpha=0.3)

            st.pyplot(fig)

            plt.close(fig)


        with col_b:

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.plot(
                k_values,
                silhouette_scores,
                marker="o"
            )

            ax.set_title("Silhouette Score")

            ax.set_xlabel("K")

            ax.set_ylabel("Silhouette Score")

            ax.grid(True, alpha=0.3)

            st.pyplot(fig)

            plt.close(fig)


        best_k = k_values[
            int(np.argmax(silhouette_scores))
        ]

        st.info(
            f"Highest Silhouette Score is for K = {best_k}. "
            "Review the Elbow plot as well before final selection."
        )


        kmeans = KMeans(
            n_clusters=best_k,
            random_state=42,
            n_init=10
        )

        cluster_df["Cluster"] = (
            kmeans.fit_predict(scaled_features)
        )


        st.write(
            f"K-Means groups taxi trips into {best_k} "
            "clusters based on distance, fare and passenger count."
        )


        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "📍 Distance vs Fare Clusters"
            )

            fig, ax = plt.subplots(figsize=(8, 5))

            for cluster in sorted(
                cluster_df["Cluster"].unique()
            ):

                data = cluster_df[
                    cluster_df["Cluster"] == cluster
                ]

                ax.scatter(
                    data["Distance_km"],
                    data["fare_amount"],
                    alpha=0.5,
                    label=f"Cluster {cluster}"
                )

            ax.set_xlabel("Distance (km)")

            ax.set_ylabel("Fare Amount")

            ax.legend()

            st.pyplot(fig)

            plt.close(fig)


        with col2:

            st.subheader("📊 Cluster Summary")

            summary = cluster_df.groupby(
                "Cluster"
            ).agg(

                Trips=("Cluster", "count"),

                Avg_Distance=("Distance_km", "mean"),

                Avg_Fare=("fare_amount", "mean"),

                Avg_Passengers=("passenger_count", "mean")

            ).round(2)

            st.dataframe(
                summary,
                width="stretch"
            )

        st.subheader("🔥 Correlation Heatmap")

        corr = filtered_df[
            [
                "fare_amount",
                "Distance_km",
                "passenger_count",
                "Hour",
                "Month"
            ]
        ].corr()

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            ax=ax
        )

        st.pyplot(fig)

        plt.close(fig)


        st.subheader("💡 Quick Insights")

        avg_fare = filtered_df["fare_amount"].mean()

        avg_distance = filtered_df["Distance_km"].mean()

        max_fare = filtered_df["fare_amount"].max()

        busiest_hour = (
            filtered_df["Hour"]
            .value_counts()
            .idxmax()
        )

        st.write(
            f"• Average taxi fare is **${avg_fare:.2f}**."
        )

        st.write(
            f"• Average trip distance is **{avg_distance:.2f} km**."
        )

        st.write(
            f"• Maximum recorded fare is **${max_fare:.2f}**."
        )

        st.write(
            f"• The busiest pickup hour is approximately **{busiest_hour}:00**."
        )

        st.write(
            "• K-Means identifies groups of trips with similar characteristics."
        )


        st.subheader("⬇️ Download Filtered Data")

        csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download CSV",
            csv,
            "uber_filtered_data.csv",
            "text/csv"
        )


    else:

        st.warning(
            "Not enough data available for K-Means clustering."
        )


elif page == "💰 Fare Prediction":

    st.title("💰 Uber Fare Prediction")

    st.caption(
        "Random Forest Regressor estimates fare using trip information."
    )


    required_features = [
        "Distance_km",
        "passenger_count",
        "Hour",
        "Month",
        "Year"
    ]


    model_data = df[
        required_features + ["fare_amount"]
    ].replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()


    if len(model_data) < 30:

        st.warning(
            "Not enough valid records to train a fare prediction model."
        )

    else:

        X = model_data[required_features]

        y = model_data["fare_amount"]


        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42
        )

        with st.spinner(
            "Training Random Forest model..."
        ):

            rf_model = RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2
            )

            rf_model.fit(
                X_train,
                y_train
            )


            y_pred = rf_model.predict(
                X_test
            )

        mae = mean_absolute_error(
            y_test,
            y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                y_pred
            )
        )

        r2 = r2_score(
            y_test,
            y_pred
        )


        st.subheader("📊 Model Performance")

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "MAE",
            f"{mae:.3f}"
        )

        m2.metric(
            "RMSE",
            f"{rmse:.3f}"
        )

        m3.metric(
            "R² Score",
            f"{r2:.3f}"
        )


        st.caption(
            "MAE and RMSE are prediction errors (lower is better); "
            "R² closer to 1 is generally better."
        )


        st.subheader("🧮 Try a Fare Prediction")

        c1, c2, c3 = st.columns(3)


        with c1:

            trip_distance = st.number_input(
                "Trip Distance (km)",
                min_value=0.1,
                max_value=100.0,
                value=5.0,
                step=0.5
            )


        with c2:

            passengers = st.number_input(
                "Passenger Count",
                min_value=1,
                max_value=6,
                value=1,
                step=1
            )


        with c3:

            trip_hour = st.slider(
                "Pickup Hour",
                0,
                23,
                12
            )


        c4, c5 = st.columns(2)


        with c4:

            trip_month = st.selectbox(
                "Pickup Month",
                list(range(1, 13)),
                index=0
            )


        with c5:

            available_years = sorted(
                model_data["Year"]
                .unique()
                .astype(int)
                .tolist()
            )

            trip_year = st.selectbox(
                "Pickup Year",
                available_years,
                index=len(available_years) - 1
            )


        if st.button(
            "Predict Fare",
            type="primary"
        ):

            input_data = pd.DataFrame([{

                "Distance_km": trip_distance,

                "passenger_count": passengers,

                "Hour": trip_hour,

                "Month": trip_month,

                "Year": trip_year

            }])


            predicted_fare = rf_model.predict(
                input_data
            )[0]


            st.success(
                f"Estimated Taxi Fare: ${predicted_fare:.2f}"
            )


        st.subheader(
            "Actual vs Predicted Fare (Test Sample)"
        )

        comparison = pd.DataFrame({

            "Actual Fare": y_test.iloc[:100].values,

            "Predicted Fare": y_pred[:100]

        })


        fig, ax = plt.subplots(figsize=(8, 4))

        ax.scatter(
            comparison["Actual Fare"],
            comparison["Predicted Fare"],
            alpha=0.5
        )

        low = min(comparison.min())

        high = max(comparison.max())

        ax.plot(
            [low, high],
            [low, high],
            linestyle="--"
        )

        ax.set_xlabel("Actual Fare")

        ax.set_ylabel("Predicted Fare")

        ax.set_title("Actual vs Predicted Fare")

        st.pyplot(fig)

        plt.close(fig)


st.divider()

st.caption(
    "Uber Taxi Data Analysis | Python • Pandas • NumPy • "
    "Matplotlib • Seaborn • Streamlit • K-Means • Random Forest"
)
