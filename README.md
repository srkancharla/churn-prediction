# Telco Customer Churn Prediction

**Objective:**  
Predict which customers are likely to churn for a telecommunications company. Proactively identifying high-risk customers helps retain them, reduce revenue loss, and improve customer satisfaction.

---

## Project Structure

churn-prediction/
│
├── data/ # Raw dataset (CSV)
├── app/ # Streamlit demo
│ └── streamlit_app.py
├── src/ # Source code
│ ├── config.py # Configuration variables (paths, params)
│ ├── preprocess.py # Data preprocessing & feature engineering
│ ├── train.py # Model training scripts
│ └── utils.py # Helper functions (metrics, plotting)
├── models/ # Saved pipeline/model
│ └── churn_model_pipeline.pkl
├── requirements.txt # Python dependencies
└── README.md # Project description & instructions

markdown
Copy code

---

## Dataset

- Customer demographics, account details, and service usage patterns.  
- Target variable: `Churn` (0 = Stayed, 1 = Churned).  
- Class imbalance: ~27% churners, ~73% non-churners.

---

## Workflow & Key Steps

1. **Data Cleaning & Preprocessing**  
   - Convert numeric columns (e.g., `TotalCharges`) and handle missing values.  
   - Encode categorical variables (binary & multi-class) with OneHotEncoder.  

2. **Handling Class Imbalance**  
   - **SMOTE (Synthetic Minority Oversampling Technique):** Oversamples churners in the training set.  
   - **XGBoost `scale_pos_weight`:** Assigns higher weight to the minority class to improve recall.  

3. **Modeling**  
   - XGBoost classifier pipeline combining preprocessing + model.  
   - Tuned hyperparameters (`max_depth`, `learning_rate`, `n_estimators`).  
   - Threshold tuning to optimize **recall for churners**, which is most important to the business.  

4. **Evaluation**  
   - Metrics: **Recall, Precision, F1-score, ROC-AUC**.  
   - Focus on maximizing **recall for churners** to catch at-risk customers.  

5. **Deployment / Demo**  
   - Interactive **Streamlit app** (`app/streamlit_app.py`) to predict churn for custom inputs.  

---

## How to Run

1. Clone the repository:
```bash
git clone https://github.com/yourusername/churn-prediction.git
cd churn-prediction
Install dependencies:

bash
Copy code
pip install -r requirements.txt
Run the Streamlit app:

bash
Copy code
streamlit run app/streamlit_app.py
Enter customer details in the app and get predicted churn probability.

