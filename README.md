# Sleep Quality Predictor

## Project Overview

Sleep Quality Predictor is a Machine Learning project that predicts a person's **Quality of Sleep** based on lifestyle and health-related information.

The project uses a neural network built with PyTorch. Optuna is used to find suitable hyperparameters, while MLflow tracks experiments, parameters, metrics, and trained models.

## Problem Statement

Sleep quality is affected by several factors, including sleep duration, physical activity, stress levels, and other lifestyle habits.

This project uses these factors to build a regression model that estimates a person's sleep quality.

## Dataset

The project uses the **Sleep Health and Lifestyle Dataset**.

The dataset contains information such as:

- Gender
- Age
- Occupation
- Sleep Duration
- Physical Activity Level
- Stress Level
- BMI Category
- Blood Pressure
- Heart Rate
- Daily Steps

**Target variable:** Quality of Sleep

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Building and training the neural network |
| Optuna | Hyperparameter optimization |
| MLflow | Experiment tracking and model logging |
| Pandas | Data handling and preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Visualizing training results |
| Google Colab | Running the project and training the model |
| Databricks | Tracking MLflow experiments |

## Project Workflow

1. **Data Loading:** Load the sleep health dataset.
2. **Data Preprocessing:** Clean the data, handle categorical features, encode them, and normalize numerical features.
3. **Data Splitting:** Divide the dataset into training, validation, and testing sets.
4. **Model Building:** Create a neural network using PyTorch.
5. **Hyperparameter Tuning:** Use Optuna to search for suitable hyperparameters.
6. **Experiment Tracking:** Use MLflow to record parameters, metrics, and model information in Databricks.
7. **Model Evaluation:** Evaluate the trained model using regression metrics and compare it with a baseline.
8. **Prediction:** Use the trained model to predict sleep quality for new inputs.

## Model Architecture

The project uses a feedforward neural network built with PyTorch.

The network includes:
- Input layer
- Two hidden layers
- ReLU activation functions
- Dropout for regularization
- Output layer for regression

## Hyperparameter Optimization

Optuna is used to find better model configurations.

The hyperparameters include:
- Learning rate
- Hidden layer size
- Dropout rate
- Batch size
- Weight decay

The objective function uses validation RMSE to compare different trials and identify the best configuration.

## Model Evaluation

The model is evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error while giving larger errors more weight.
- **Baseline Comparison:** Compares the neural network against a simple mean-prediction baseline.

The test dataset is kept separate from model training and hyperparameter tuning.

## Experiment Tracking with MLflow

MLflow is used to track:
- Experiment runs
- Hyperparameters
- Training and validation metrics
- Test performance
- Trained model information

Experiments are tracked in Databricks.

## Running the Project

The project is designed to run in Google Colab.

1. Open `colab.ipynb` in Google Colab.
2. Upload the project ZIP file.
3. Install the required libraries.
4. Configure Databricks credentials in the notebook.
5. Run the data loading and preprocessing steps.
6. Run the model and training scripts.
7. View the Optuna results and MLflow experiment runs.
8. Review the evaluation results and generated outputs.

## Project Structure

```text
sleep-quality/
│
├── colab.ipynb
├── data.py
├── download_data.py
├── model.py
├── train.py
├── tracking.py
├── predict.py
├── sleep_data.csv
├── requirements.txt
│
├── web/
│   ├── app.py
│   └── requirements.txt
│   └── model.json
    
│
├── info.json
├── loss.png
└── README.md
```

## Outputs

The project generates:
- Trained model weights
- Training loss visualization
- Model and experiment information
- MLflow experiment runs and metrics
- A JSON file containing the trained model weights and preprocessing information for the web application

## Links

- **GitHub Repository:** https://github.com/zughainaanjum/sleep-quality
- **Web Application:** https://sleep-quality-004.vercel.app/

---

**Project:** Sleep Quality Predictor  
**Course:** Machine Learning
