# 🚖 Uber Taxi Analytics & Fare Prediction

An interactive data analytics dashboard built on **200,000+ Uber trip records**. It covers data cleaning, feature engineering, trip segmentation with K-Means, and fare prediction with a Random Forest model.

**🔗 Live Demo:** https://uber-taxi-data-analysis.streamlit.app/

## Features
- **Overview & Analysis:** KPI cards, trips by hour, weekday and month, fare and distance distributions, with year and month filters
- **ML & Insights:** K-Means clustering (Elbow Method + Silhouette Score), cluster summary, correlation heatmap, downloadable filtered data
- **Fare Prediction:** enter distance, passengers, hour, month and year to get a predicted fare

## Approach
1. Cleaned the data: removed nulls, duplicates, invalid fares, zero or unrealistic distances (kept ~193,000 trips)
2. Engineered features: trip distance using the **Haversine formula**, plus hour, weekday, month and year
3. Segmented trips using **K-Means** (K chosen with Elbow Method and Silhouette Score)
4. Trained a **Random Forest Regressor** to predict fares

## Model Performance (test set, 80/20 split)
| Metric | Value |
|--------|-------|
| R² Score | 0.80 |
| MAE | $2.19 |
| RMSE | $4.45 |

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` – Streamlit dashboard
- `analysis.py` – exploratory analysis and modelling script
- `uber.csv` – dataset
- `requirements.txt` – dependencies
