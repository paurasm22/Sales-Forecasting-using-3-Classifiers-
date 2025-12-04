
# 📘 **Store Item Sales Demand Forecasting (Time Series Regression Project)**

Forecasting future store-item sales using traditional ML regression models.

---

## 📌 **Project Overview**

This project predicts **daily item sales** for a retail store using machine learning regression models.
The dataset contains historical sales for multiple store–item combinations, and the goal is to build a model that can accurately forecast future demand.

We train **three separate regression models** and compare their performance:

* **Linear Regression** (baseline)
* **Random Forest Regressor**
* **XGBoost Regressor**

The XGBoost model produced the best results with the highest R² and lowest error.

---

## 📂 **Dataset**

**Source:** Kaggle — *Store Item Demand Forecasting Challenge*
[https://www.kaggle.com/datasets/felixzhao/productdemandforecasting](https://www.kaggle.com/datasets/felixzhao/productdemandforecasting)

Dataset contains:

* `date`
* `store`
* `item`
* `sales`

---

## 🧠 **Feature Engineering**

### ✔ 1. Date Features

We extract time-related components to help the model understand patterns:

* Year
* Month
* Weekday
* Day of Month

Example:

```python
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['weekday'] = df['date'].dt.weekday
```

---

### ✔ 2. Lag Features (Important for Time Series)

Lag features help models learn from past sales values:

```python
df['lag_1'] = df.groupby(['store','item'])['sales'].shift(1)
df['lag_7'] = df.groupby(['store','item'])['sales'].shift(7)
df['lag_30'] = df.groupby(['store','item'])['sales'].shift(30)
```

These represent:

* Sales yesterday
* Sales last week
* Sales last month

They significantly improve model performance.

---

### ✔ 3. Target Variable

The target is simply:

```
sales
```

Our goal → predict future sales using historical features.

---

## 🛠️ **Modeling Approach**

### Models Trained:

#### 🔹 1. Linear Regression

Simple and interpretable baseline.

#### 🔹 2. Random Forest Regressor

Can capture nonlinear patterns in sales.

#### 🔹 3. XGBoost Regressor

Boosting model that performs exceptionally well in forecasting tasks.

---

## ▶️ **Model Evaluation**

We evaluate the models using:

* **MSE** (Mean Squared Error)
* **MAE** (Mean Absolute Error)
* **R² Score** (Coefficient of Determination)

---

## 📊 **Model Performance**

```
Linear Regression
MSE  = 103.83
MAE  = 7.81
R²   = 0.8957

Random Forest
MSE  = 83.40
MAE  = 7.03
R²   = 0.9162

XGBoost
MSE  = 76.46
MAE  = 6.73
R²   = 0.9232
```

### ⭐ **XGBoost gives the best performance overall**

* Lowest error
* Highest R²
* Best generalization

---

## 🧩 **Project Structure**

```
├── data/
│   └── train.csv
├── notebooks/
│   ├── feature_engineering.ipynb
│   ├── model_training.ipynb
├── src/
│   ├── build_features.py
│   ├── train_models.py
│   └── evaluate.py
├── README.md
└── requirements.txt
```

---

## 🚀 **How to Run the Project**

1. Install requirements:

```bash
pip install -r requirements.txt
```

2. Run feature engineering:

```bash
python src/build_features.py
```

3. Train models:

```bash
python src/train_models.py
```

4. View results in logs or output folder.

---

## 📌 **Key Learnings**

This project demonstrates:

* Time-series feature engineering
* Lag-based features
* Applying regression techniques to forecasting
* Comparing multiple ML models
* Using R², MAE, MSE for evaluation

These methods are used in real retail forecasting applications such as:

* Inventory management
* Supply chain optimization
* Demand planning
* Marketing and replenishment

---

## 🛠️ **Future Improvements**

To further improve accuracy:

### ✔ Add more lag features

`lag_14`, `lag_60`, rolling mean, rolling std

### ✔ Use advanced forecasting models

* LightGBM
* CatBoost
* Prophet
* LSTM / GRU (Deep Learning)

### ✔ Hyperparameter tuning

Using RandomizedSearchCV or Optuna.

### ✔ Incorporate holiday or seasonality indicators

---

## 🏁 **Conclusion**

This Sales Demand Forecasting project provides an end-to-end workflow:

✔ Data cleaning
✔ Feature engineering
✔ Time-series modeling
✔ ML model comparison
✔ Interpretation and business value

The XGBoost model achieved the strongest results and is recommended for real-world forecasting.

