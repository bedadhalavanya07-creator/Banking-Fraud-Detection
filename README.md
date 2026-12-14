# Banking Fraud Detection System

## 1. Project Overview
The Banking Fraud Detection System is a Machine Learning project that identifies whether a credit card transaction is genuine or fraudulent.

It uses a Random Forest algorithm to detect suspicious transactions based on transaction details.

## 2. Problem Statement
Credit card fraud is a major problem in online banking. This project helps identify fraudulent transactions using machine learning techniques.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 4. Machine Learning Algorithm
Random Forest Classifier

## 5. Dataset
Credit Card Fraud Detection Dataset from Kaggle.

## 6. Project Features
- Data analysis and visualization
- Data preprocessing
- Fraud detection using Machine Learning
- Model evaluation
- Web application using Streamlit

## 7. Project Structure
```text
Banking_Fraud_Detection/
├── app/
│   └── app.py
├── dataset/
│   └── creditcard.csv
├── models/
│   └── fraud_model.pkl
├── notebooks/
│   ├── data_analysis.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   └── model_evaluation.py
└── README.md
```

## 8. How to Run the Project

Install the required libraries:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit
```

Run the application:

```bash
python -m streamlit run app/app.py
```

## 9. Output
The application displays whether a transaction is genuine or fraudulent based on the trained model.

## 10. Conclusion
This project demonstrates how machine learning can help detect credit card fraud and support safer banking transactions.