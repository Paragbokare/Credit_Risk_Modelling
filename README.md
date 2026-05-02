# 🏦 AI Credit Risk Assessment Engine

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Streamlit](https://img.shields.io/badge/Streamlit-%23FF4B4B.svg?style=for-the-badge&logo=Streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-%23EB4034.svg?style=for-the-badge&logo=xgboost&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

**An intelligent loan approval system that estimates the probability of default using advanced ensemble learning.**

![Model Performance](model_performance.png)
*(Confusion Matrix / ROC Curve showing the model's predictive performance)*

## 📌 Project Overview

In the financial sector, minimizing non-performing assets (NPAs) is critical. This project builds a production-ready predictive model to assess the creditworthiness of loan applicants.

By analyzing key demographic and financial features (such as income, employment length, and credit history), the system predicts whether a user is a **High Risk** (likely to default) or **Low Risk** candidate. The model is integrated into a user-friendly Streamlit web interface for real-time inference.

## 🛠️ Technical Architecture & Workflow

The system is engineered into three decoupled components to ensure scalability and maintainability.

### 1. Data Pipeline & Model Training (`credit_risk_model.ipynb`)
The training phase involves rigorous preprocessing to ensure model robustness:
* **Feature Engineering:**
    * **One-Hot Encoding:** Categorical variables like `Loan Intent` and `Home Ownership` are transformed into binary vectors to make them machine-readable.
    * **Scaling:** Continuous variables (e.g., `Age`, `Income`) are normalized using `StandardScaler` or `MinMaxScaler` to prevent features with larger magnitudes from dominating the loss function.
* **Model Selection:** The core engine utilizes **XGBoost (Extreme Gradient Boosting)** or **Random Forest**. These ensemble methods are chosen for their ability to handle non-linear relationships and feature interactions better than linear models.
* **Handling Imbalance:** Techniques (like SMOTE or class weights) are applied to address the inherent class imbalance in credit data (where defaults are rarer than non-defaults).

### 2. Inference Engine (`prediction_helper.py`)
This module acts as the bridge between the raw user input and the trained model. It replicates the exact transformations used during training to ensure consistency:
* **Input Standardization:** Raw inputs from the UI are mapped to the expected feature schema. For example, a user selecting "Rent" for home ownership is converted to `[1, 0, 0, 0]` (depending on the encoding).
* **Pipeline Execution:**
    1.  Load serialized artifacts (`model.joblib`, `scaler.joblib`).
    2.  Apply scaling to numerical inputs.
    3.  Merge with encoded categorical features.
    4.  Pass the processed vector to the model for prediction.

### 3. Interactive Dashboard (`main.py`)
* **Framework:** Built with **Streamlit** for rapid prototyping and deployment.
* **User Experience:** Provides a clean form for data entry and visualizes the risk score using color-coded metrics (Green for Safe, Red for Risky).

## 📊 Key Features

* **Real-time Inference:** optimized prediction latency for instant feedback.
* **Probability Scoring:** Outputs a precise probability (0-100%) of default rather than a simple binary output, aiding in risk-tiered decision making.
* **Modular Codebase:** Separation of concerns (Frontend vs. Inference Logic) allows for easy integration into larger banking systems via API.

## 🚀 How to Run

1.  **Clone the repository**
    ```bash
    git clone [https://github.com/yourusername/AI-Credit-Risk-Engine.git](https://github.com/yourusername/AI-Credit-Risk-Engine.git)
    cd AI-Credit-Risk-Engine
    ```

2.  **Install dependencies**
    ```bash
    pip install pandas numpy scikit-learn streamlit xgboost joblib
    ```

3.  **Run the Dashboard**
    ```bash
    streamlit run main.py
    ```

4.  **Usage**
    * Enter applicant details (Age, Annual Income, Loan Rate, etc.).
    * Click **"Calculate Risk"**.
    * View the prediction result.

## 📂 File Structure

* `credit_risk_model.ipynb`: Jupyter notebook containing EDA, Feature Engineering, and Model Training loops.
* `main.py`: The entry point for the Streamlit web application.
* `prediction_helper.py`: Helper module containing the `preprocess_input` function and loading logic.
* `model_performance.png`: Visualization of the model's accuracy/AUC score.
