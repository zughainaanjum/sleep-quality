# os lets us read environment variables
import os

# MLflow records each training run's settings and results
import mlflow


# Choose where MLflow saves the records
def setup_mlflow():
    # Databricks if it's set up, otherwise a local sqlite file
    # DATABRICKS_HOST exists only if we set it in the terminal
    if "DATABRICKS_HOST" in os.environ:
        mlflow.set_tracking_uri("databricks")
        # Databricks needs the experiment inside the user's folder
        mlflow.set_experiment(f"/Users/{os.environ['DATABRICKS_EMAIL']}/sleep-quality")
    # Otherwise save to a database file on this computer
    else:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("sleep-quality")
    # Show which location is being used
    print("MLflow tracking:", mlflow.get_tracking_uri())
