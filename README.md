# Dynamic-Pricing-Engine
A Python-based project for demand forecasting and price sensitivity analysis using historical retail sales data. The repository includes data preprocessing, feature engineering, Random Forest demand prediction, and causal inference-based price elasticity estimation to simulate revenue and optimize pricing decisions.

# Stores Sales Forecasting & Price Sensitivity Analysis

This project provides a complete pipeline for demand forecasting and price sensitivity analysis using historical retail sales data. It leverages machine learning and causal inference techniques to help businesses optimize pricing and understand factors affecting product demand.

## Features

1. Data Preprocessing  
   - Removes invalid rows with zero sales or quantity.  
   - Creates unit price and log-transformed demand.  
   - Encodes categorical variables using one-hot encoding.  

2. Demand Forecasting 
   - Uses a Random Forest Regressor to predict log-transformed product demand.  
   - Evaluates model performance with R² and RMSE metrics.  
   - Visualizes the top features influencing demand.  

3. Price Sensitivity Analysis (Causal Inference)  
   - Estimates price elasticity of demand using OLS regression.  
   - Quantifies the causal effect of price and discount on demand.  
   - Simulates revenue and demand across different price points.  
   - Generates interactive plots for revenue optimization and demand response.  

## Technologies Used

- Python 3.x  
- Pandas, NumPy  
- Scikit-learn  
- Statsmodels  
- Matplotlib, Seaborn, Plotly  


   
