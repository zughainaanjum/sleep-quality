# Sleep Quality Predictor

A machine learning project that predicts a person's self-reported sleep quality score using lifestyle and health-related information. Built using **PyTorch, Optuna, MLflow, and FastAPI**, with experiment tracking through Databricks and a web application deployed on Vercel.

> **Note:** This is an educational prediction project, not a medical diagnostic tool.

## Features

- Predicts sleep quality using lifestyle and health-related inputs.
- Uses a PyTorch neural network for regression.
- Uses Optuna to find suitable hyperparameters.
- Tracks experiments, parameters, metrics, and artifacts using MLflow.
- Supports Databricks experiment tracking.
- Supports GPU training through Google Colab.
- Includes a web application for making predictions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Neural network and model training |
| Optuna | Hyperparameter optimization |
| MLflow | Experiment tracking |
| Databricks | Cloud experiment tracking |
| Pandas | Data handling |
| NumPy | Numerical operations |
| Matplotlib | Training loss visualization |
| FastAPI | Prediction web application |
| Vercel | Web application deployment |
| Google Colab | Cloud GPU environment |

## Project Structure

```text
sleep-quality/
│
├── colab.ipynb
├── download_data.py
├── data.py
├── model.py
├── train.py
├── tracking.py
├── predict.py
├── sleep_data.csv
├── requirements.txt
│
├── web/
│   ├── app.py
│   ├── model.json
│   └── requirements.txt
│
├── README.md
└── VIVA.md
```

### Main Files

| File | Description |
|---|---|
| `download_data.py` | Downloads the sleep dataset from Kaggle. |
| `data.py` | Cleans the data, encodes categorical features, scales numerical features, and splits the dataset. |
| `model.py` | Defines the PyTorch neural network and dataset class. |
| `train.py` | Trains the model, runs Optuna trials, evaluates performance, and saves the model. |
| `tracking.py` | Configures MLflow for local or Databricks experiment tracking. |
| `predict.py` | Loads the trained model and makes an example prediction. |
| `colab.ipynb` | Runs the project in Google Colab. |
| `web/app.py` | Provides the web interface and prediction endpoint. |
| `web/model.json` | Contains exported model weights and preprocessing information for the web application. |

## Dataset

**Dataset:** [Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)

The dataset contains information about sleep duration, physical activity, stress levels, BMI category, blood pressure, heart rate, daily steps, and sleep quality.

**Target variable:** `Quality of Sleep`

The project uses sleep quality as a numerical target, making this a regression problem.

## Machine Learning Workflow

1. **Data collection:** Download the dataset from Kaggle.
2. **Data preprocessing:** Remove identifiers and duplicates, split blood pressure into numerical features, encode categorical variables, and scale numerical features.
3. **Data splitting:** Divide the data into training, validation, and testing sets using a 60/20/20 split.
4. **Model creation:** Build a feed-forward neural network using PyTorch.
5. **Hyperparameter tuning:** Use Optuna with the TPE sampler to explore different model configurations.
6. **Experiment tracking:** Log parameters, training metrics, validation metrics, and model artifacts using MLflow.
7. **Evaluation:** Evaluate the final model on the test set and compare it against a mean-prediction baseline.
8. **Prediction:** Load the trained model to predict sleep quality for new inputs.

## Model Architecture

The project uses a feed-forward neural network with:

- Input layer: Number of preprocessed features.
- First hidden layer: Configurable number of neurons.
- Second hidden layer: Half the neurons of the first hidden layer.
- Activation function: ReLU.
- Dropout: Used to reduce overfitting.
- Output layer: One numerical sleep-quality prediction.

**Loss function:** Mean Squared Error (MSE)

**Optimizer:** Adam

## Optuna Hyperparameter Optimization

Optuna searches for suitable model configurations by testing different combinations of:

| Hyperparameter | Search Range |
|---|---|
| Learning rate | 0.005–0.05 |
| Hidden layer size | 8, 16, 32 |
| Dropout | 0.0–0.4 |
| Batch size | 8, 16, 32 |
| Weight decay | 0.000001–0.01 |

- Number of trials: 20
- Epochs per trial: 100
- Optimization objective: Minimize validation RMSE.
- Sampler: TPE (Tree-structured Parzen Estimator).

After tuning, the best hyperparameters are used to train the final model.

## Experiment Tracking with MLflow and Databricks

MLflow records the experiments and their results.

The project supports two tracking options:

**Local tracking**
- Uses a local SQLite database.
- Stores experiment information and artifacts on the computer.

**Databricks tracking**
- Uses a Databricks workspace.
- Stores experiment runs, hyperparameters, metrics, and artifacts remotely.
- Uses a personal access token for authentication.

The `tracking.py` file automatically selects Databricks tracking when the Databricks environment variables are configured.

Never upload access tokens or credentials to GitHub.

## Running the Project Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd sleep-quality
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

```bash
python download_data.py
```

This downloads the dataset and saves it as `sleep_data.csv`.

### 5. Check the model

```bash
python model.py
```

### 6. Train the model

```bash
python train.py
```

This runs the Optuna trials, trains the final model, evaluates it, and saves the required outputs.

### 7. Make a prediction

```bash
python predict.py
```

### 8. View MLflow experiments locally

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open:

```text
http://127.0.0.1:5000
```

## Running Through Google Colab

The project includes `colab.ipynb` for running the model using Google Colab.

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `colab.ipynb`.
3. Select **Runtime → Change runtime type → T4 GPU**.
4. Run the notebook cells in order.
5. Upload the project ZIP when requested.
6. Run the Databricks connection cell if remote experiment tracking is required.
7. Run the training cell to execute the Optuna trials.
8. View the loss graph and test a prediction.

Colab provides the environment for model training, while MLflow can send experiment results to Databricks.

GPU availability depends on Colab's resource limits.

## Databricks Configuration

To send experiment results to Databricks:

1. Create a Databricks workspace.
2. Create an experiment named `sleep-quality`.
3. Generate a personal access token with the required MLflow scope.
4. Configure the workspace URL, login email, and token through environment variables.

Required environment variables:

```text
DATABRICKS_HOST
DATABRICKS_EMAIL
DATABRICKS_TOKEN
```

The project uses the following experiment path:

```text
/Users/YOUR-DATABRICKS-EMAIL/sleep-quality
```

The existing `tracking.py` file handles the connection and experiment selection.

## Web Application Deployment on Vercel

The project includes a FastAPI web application in the `web` folder.

### Before deployment

Run the training script:

```bash
python train.py
```

This generates `web/model.json`, which contains the trained model weights and preprocessing information.

Make sure the latest `web/model.json` is committed to GitHub.

### Deploy

1. Push the updated project to GitHub.
2. Open [Vercel](https://vercel.com/).
3. Select **Add New → Project**.
4. Import your GitHub repository.
5. Set the Root Directory to `web`.
6. Select the appropriate Python/FastAPI framework preset if prompted.
7. Deploy the project.

Vercel uses `web/app.py` as the FastAPI application and `web/requirements.txt` for its dependencies.

After deployment, open the generated URL and enter the required sleep and lifestyle information to receive a prediction.

The application also provides a `POST /predict` endpoint.

## Evaluation Metrics

The final model is evaluated using:

- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted sleep-quality scores.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures how much variation in the target is explained by the model.

The neural network is also compared against a baseline that predicts the average training-set sleep-quality score.

Actual evaluation results should be recorded from the training output.

## Limitations

- The dataset is relatively small.
- Model performance may vary depending on the train, validation, and test split.
- Predictions are estimates based on the available dataset.
- The model identifies patterns in the data but does not establish cause-and-effect relationships.

## Future Improvements

- Experiment with additional neural network architectures.
- Explore additional hyperparameter ranges.
- Improve model generalization with more data.
- Improve the web interface and user experience.
- Add further model evaluation and monitoring.

---

**Project:** Sleep Quality Predictor  
**Main Technologies:** PyTorch, Optuna, MLflow, Databricks, FastAPI  
**Deployment:** Vercel
