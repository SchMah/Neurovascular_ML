# Neurovascular Stroke Prediction 

The goal of this project is to build a machine learning model that predicts likelihood of developing stroke based on health/sociodemographic related factors. 

Dataset can be downloaded from [here](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset). It contains 5110 entries which is heavily imbalanced.

**Key Features:** Age, Glucose Level, BMI, Smoking Status, and History of Heart Disease.

**Processing:** First, I performed data exploration/visualization to see if there are any features that can be informative or need further consideration. Then, I used **SMOTE** to generate synthetic stroke cases for training and a **ColumnTransformer** to handle missing BMI values (Median Imputation) and categorical encoding. 

I compared three different models to see which one could handle the imbalance best.

* **Logistic Regression (Baseline):** It captured **77%** of all stroke cases (Recall) but predicted many healthy people as at-risk.
* **Random Forest & XGBoost:** While Random Forest and XGBoost achieved **92% Accuracy**, they were practically useless for diagnosis because they missed ~90% of stroke cases. The simpler Logistic Regression proved superior for this specific imbalanced problem.

**The Solution (Tuned Logistic Regression):** By optimizing the Decision Threshold to **0.81**, I created a balanced model. It maintained an ability to detect strokes (**53% Recall**) while cutting false alarms in half compared to the baseline.