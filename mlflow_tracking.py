import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Create MLflow experiment
mlflow.set_experiment("House_Price_Experiment")

# Training data
X = [[500], [750], [1000], [1250], [1500], [1750], [2000]]
y = [20, 30, 40, 50, 60, 70, 80]

# Start MLflow run
with mlflow.start_run():

    # Train model
    model = LinearRegression()
    model.fit(X, y)

    # Predictions
    predictions = model.predict(X)

    # Calculate metrics
    mse = mean_squared_error(y, predictions)
    r2 = r2_score(y, predictions)

    # Log parameters
    mlflow.log_param("model", "Linear Regression")
    mlflow.log_param("data_points", len(X))

    # Log metrics
    mlflow.log_metric("mean_squared_error", mse)
    mlflow.log_metric("r2_score", r2)

    # Log trained model as an artifact
    mlflow.sklearn.log_model(model, "house_price_model")

    print("Model trained successfully!")
    print("MSE:", mse)
    print("R2 Score:", r2)
    print("MLflow tracking completed successfully!")