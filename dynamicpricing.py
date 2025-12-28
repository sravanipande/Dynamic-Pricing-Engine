import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import statsmodels.api as sm


# Load dataset
df = pd.read_csv("stores_sales_forecasting.csv", encoding="latin1")

# Remove invalid rows
df = df[(df["Sales"] > 0) & (df["Quantity"] > 0)]

# Create unit price
df["Price"] = df["Sales"] / df["Quantity"]

# Log transform demand
df["Log_Quantity"] = np.log1p(df["Quantity"])

# Encode categorical variables
df = pd.get_dummies(
    df,
    columns=["Ship Mode", "Segment", "Region", "Category", "Sub-Category"],
    drop_first=True
)

# Separate features and target
X = df.drop(["Sales", "Quantity", "Log_Quantity", "Profit"], axis=1)
y = df["Log_Quantity"]

# Keep only numeric columns
X = X.select_dtypes(include=[np.number])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train demand forecasting model
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nDemand Forecasting Performance")
print("R2 Score:", round(r2, 3))
print("RMSE:", round(rmse, 3))

# Plot feature importance
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(x="Importance", y="Feature", data=importance_df)
plt.title("Top Factors Affecting Demand")
plt.tight_layout()
plt.show()

# Prepare data for price sensitivity analysis
causal_df = df[["Quantity", "Price", "Discount"]].copy()

causal_df["log_quantity"] = np.log1p(causal_df["Quantity"])
causal_df["log_price"] = np.log1p(causal_df["Price"])

# Run regression model
X_causal = sm.add_constant(causal_df[["log_price", "Discount"]])
y_causal = causal_df["log_quantity"]

causal_model = sm.OLS(y_causal, X_causal).fit()

print("\nPrice Sensitivity Model")
print(causal_model.summary())

# Simulate revenue across price points
base_price = df["Price"].median()
price_range = np.linspace(base_price * 0.7, base_price * 1.3, 20)

elasticity = causal_model.params["log_price"]

predicted_demand = np.exp(
    causal_model.params["const"] +
    elasticity * np.log(price_range)
)

revenue = price_range * predicted_demand

simulation_df = pd.DataFrame({
    "Price": price_range,
    "Predicted_Demand": predicted_demand,
    "Revenue": revenue
})

# Plot revenue curve
fig1 = px.line(
    simulation_df,
    x="Price",
    y="Revenue",
    title="Revenue Simulation Under Different Prices"
)
fig1.show()

# Plot demand response
fig2 = px.line(
    simulation_df,
    x="Price",
    y="Predicted_Demand",
    title="Demand Response to Price Changes"
)
fig2.show()

print("\nDynamic pricing pipeline executed successfully.")
