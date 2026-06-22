# 🚗 Used Car Price Prediction

A machine learning project that predicts the selling price of used cars using the CarDekho dataset. The project covers the full ML pipeline — from data cleaning and feature engineering to model benchmarking and hyperparameter tuning.

---

## 📁 Project Structure

```
├── used_car_price_prediction.ipynb   # Main notebook
├── cardekho_dataset.csv              # Dataset
└── README.md
```

---

## 📊 Dataset

**Source:** CarDekho Dataset  
**Target Variable:** `selling_price`

### Features Used

| Feature | Type | Description |
|---|---|---|
| `model` | Categorical | Car model name |
| `seller_type` | Categorical | Individual / Dealer / Trustmark Dealer |
| `fuel_type` | Categorical | Petrol / Diesel / CNG / Electric |
| `transmission_type` | Categorical | Manual / Automatic |
| `vehicle_age` | Numerical | Age of the vehicle (years) |
| `km_driven` | Numerical | Total kilometers driven |
| `mileage` | Numerical | Fuel efficiency (km/l) |
| `engine` | Numerical | Engine displacement (cc) |
| `max_power` | Numerical | Max power output (bhp) |
| `seats` | Numerical | Number of seats |

> **Dropped columns:** `Unnamed: 0`, `brand`, `car_name` (redundant or high-cardinality identifiers)

---

## ⚙️ Workflow

### 1. Data Cleaning & EDA
- Checked for null values and data types
- Identified numerical, categorical, discrete, and continuous features
- Explored distributions and feature relationships

### 2. Preprocessing Pipeline
Built using `sklearn`'s `ColumnTransformer`:
- **OneHotEncoder** (with `handle_unknown='ignore'`) for categorical columns
- **StandardScaler** for numerical columns

### 3. Model Training — Baseline
Benchmarked 7 regression models on default parameters:

| Model |
|---|
| Linear Regression |
| Lasso |
| Ridge |
| ElasticNet |
| Random Forest Regressor |
| K-Neighbors Regressor |
| Decision Tree Regressor |

### 4. Hyperparameter Tuning
Applied `RandomizedSearchCV` on all 7 models:
- `n_iter = 100`
- `cv = 3`
- `n_jobs = -1`

### 5. Final Models — Best Parameters

| Model | Key Tuned Parameters |
|---|---|
| KNN | `n_neighbors=7`, `weights='distance'`, `p=2` |
| Random Forest | `n_estimators=200`, `max_depth=20`, `max_features='sqrt'` |
| Linear Regression | `fit_intercept=True`, `positive=False` |
| Ridge | `alpha=1`, `solver='auto'` |
| Lasso | `alpha=10`, `max_iter=5000` |
| ElasticNet | `alpha=0.001`, `l1_ratio=0.7`, `max_iter=1000` |
| Decision Tree | `max_depth=None`, `min_samples_leaf=4`, `criterion='squared_error'` |

---

## 📏 Evaluation Metrics

Each model was evaluated on both train and test sets using:
- **R² Score** — goodness of fit
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error

> 🏆 **Random Forest Regressor** delivered the best performance after tuning.

---

## 🛠️ Tech Stack

- **Python 3**
- `pandas`, `numpy` — data handling
- `matplotlib`, `seaborn`, `plotly` — visualization
- `scikit-learn` — preprocessing, modeling, evaluation, hyperparameter tuning

---

## 🚀 How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/your-username/used-car-price-prediction.git
   cd used-car-price-prediction
   ```

2. Install dependencies
   ```bash
   pip install pandas numpy matplotlib seaborn plotly scikit-learn jupyter
   ```

3. Launch the notebook
   ```bash
   jupyter notebook used_car_price_prediction.ipynb
   ```

---

## 📌 Key Takeaways

- A clean `ColumnTransformer` pipeline ensures no data leakage between train and test splits
- Baseline model comparison before tuning reveals which algorithms are worth investing in
- `RandomizedSearchCV` is efficient for large hyperparameter spaces compared to full grid search
- Random Forest consistently outperforms linear models on this non-linear regression task

---

## 👤 Author

**Your Name**  
[LinkedIn](https://www.linkedin.com/in/your-profile) | [GitHub](https://github.com/your-username)
