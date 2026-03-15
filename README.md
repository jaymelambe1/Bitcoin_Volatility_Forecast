# Predicting Volatility for Financial Time Series Using Machine Learning

This repository contains the code for my Final Year Project which investigates whether machine learning models can improve short-term Bitcoin volatility forecasting compared to traditional baseline models.

The project uses approximately two years of minute-level cryptocurrency price data to construct hourly volatility measures and train machine learning models to predict the next hour’s volatility.

---

## Live Application

The trained model is deployed as a live web application which generates hourly volatility forecasts using real market data.

Live dashboard:  
https://web-production-7009.up.railway.app/

---

## Project Pipeline

The system follows this pipeline:

1. Collect minute-level Bitcoin and Ethereum price data
2. Aggregate data into hourly intervals
3. Compute realised volatility and walking distance
4. Engineer predictive features
5. Train machine learning models (Random Forest and XGBoost)
6. Deploy the final model as a live web application

---

## Repository Structure

deployment/  
- app.py – Flask application for live predictions  
- feature_engineering.py – Feature construction from live market data  
- rf_model.pkl – Trained Random Forest model  
- feature_columns.json – Feature configuration used by the model  
- templates/ – HTML files for the dashboard  
- static/ – CSS styling for the dashboard  

download_market_data.py – Script for downloading historical market data  
build_datasets.py – Aggregates minute data and constructs features  
train_core_models.py – Model training and evaluation  
freeze_model.py – Saves the trained model for deployment  

---

## Model Performance

The Random Forest model achieved:

- ~26% improvement in Mean Absolute Error compared to the persistence baseline
- R² of approximately 0.55 on the test dataset
- Directional accuracy of around 72%

The model was also evaluated during live deployment where it continued to outperform baseline models on real-time data.

---

## Technologies Used

Python  
Pandas  
Scikit-learn  
XGBoost  
Flask  
APScheduler  
Coinbase API  
Railway (deployment)

---

## Author

Jayme Lambe  
Final Year Project – 2026