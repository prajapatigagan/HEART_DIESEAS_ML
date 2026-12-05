# ❤️ Heart Disease Prediction using Machine Learning

A machine learning project that predicts the likelihood of heart disease from patient health parameters, deployed as an interactive **Streamlit** web app.

🔗 **Live Demo:** [heartdieseasml-gagan001.streamlit.app](https://heartdieseasml-gagan001.streamlit.app/)

---

## 📌 Overview

The project covers the full ML workflow: data exploration, cleaning, encoding, scaling, model comparison, and deployment. Five classification models were trained and compared, and the best-performing one (**KNN**) was saved and used in the Streamlit app.

## 📊 Dataset

- **File:** `heart.csv`
- **Size:** 918 records, 11 input features + 1 target
- **Target:** `HeartDisease` (1 = heart disease, 0 = normal)

| Feature | Description |
|---|---|
| Age | Age of the patient |
| Sex | M / F |
| ChestPainType | ATA, NAP, ASY, TA |
| RestingBP | Resting blood pressure |
| Cholesterol | Serum cholesterol |
| FastingBS | Fasting blood sugar (1 if > 120 mg/dl) |
| RestingECG | Normal, ST, LVH |
| MaxHR | Maximum heart rate achieved |
| ExerciseAngina | Exercise-induced angina (Y / N) |
| Oldpeak | ST depression induced by exercise |
| ST_Slope | Up, Flat, Down |

## 🧹 Data Cleaning & Preprocessing

- Checked for null values and duplicates (none found)
- `Cholesterol = 0` and `RestingBP = 0` are invalid values, so they were replaced with the mean of the valid (non-zero) entries
- Categorical columns encoded using **One-Hot Encoding** (`drop_first=True`)
- Features scaled with **StandardScaler**
- Train/Test split: **80/20**, stratified, `random_state=42`

## 🤖 Models & Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 0.8750 | 0.8878 |
| **KNN** | **0.8859** | **0.8986** |
| Naive Bayes | 0.8696 | 0.8788 |
| Decision Tree | 0.7717 | 0.7879 |
| SVM | 0.8641 | 0.8804 |

✅ **KNN** gave the best accuracy and F1 score, so it was selected for deployment.

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib
- **Deployment:** Streamlit

## 📁 Project Structure

```
├── app.py                 # Streamlit app
├── heart.csv              # Dataset
├── notebook.ipynb         # EDA, preprocessing, model training
├── KNN_heart.pkl          # Trained KNN model
├── scaler.pkl             # Fitted StandardScaler
├── columns.pkl            # Feature column order
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

## ⚠️ Disclaimer

This project is for **educational purposes only** and is not a substitute for professional medical advice, diagnosis, or treatment.

## 👨‍💻 Author

**Gagandeep**
B.Tech Information Technology, ITM Gwalior
