# Movie Review Sentiment Analysis

## Project Overview

This project is a machine learning web application that predicts whether a movie review is positive or negative.

The model is trained on the IMDb Movie Review Dataset using Natural Language Processing techniques such as text preprocessing, TF-IDF vectorization, and Logistic Regression classification.

The final application is built with Streamlit and allows users to enter a movie review and receive a sentiment prediction with confidence scores.

---

## Dataset

Dataset used:

IMDb Dataset of 50K Movie Reviews  
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

The dataset contains two columns:

- `review`: movie review text
- `sentiment`: positive or negative label

Due to file size, the dataset is not included in this repository.

Download it from Kaggle and place it inside:

```text
data/IMDB Dataset.csv
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- BeautifulSoup

---

## Machine Learning Workflow

1. Load IMDb movie review dataset
2. Clean HTML tags and unwanted characters
3. Convert text to lowercase
4. Remove URLs and special characters
5. Convert text into numerical features using TF-IDF
6. Train Logistic Regression classifier
7. Evaluate model performance
8. Save model, metrics, and visualization graphs
9. Build Streamlit prediction app

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

Evaluation graphs are saved in:

```text
visualizations/
```

Metrics are saved in:

```text
reports/metrics.json
```

---

## Project Structure

```text
movie-review-sentiment-analysis/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── IMDB Dataset.csv
│
├── models/
│   └── sentiment_model.joblib
│
├── reports/
│   └── metrics.json
│
├── visualizations/
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── model_metrics.png
│
└── src/
    ├── __init__.py
    ├── train_model.py
    └── text_preprocessing.py
```

---

## How to Run the Project

### 1. Install dependencies

```bash
python3.11 -m pip install -r requirements.txt
```

### 2. Add dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Place the CSV file here:

```text
data/IMDB Dataset.csv
```

### 3. Train the model

```bash
python3.11 src/train_model.py
```

This creates:

```text
models/sentiment_model.joblib
reports/metrics.json
visualizations/class_distribution.png
visualizations/confusion_matrix.png
visualizations/roc_curve.png
visualizations/model_metrics.png
```

### 4. Run the Streamlit app

```bash
python3.11 -m streamlit run app.py
```

Open the local URL shown in the terminal.

Usually:

```text
http://localhost:8501
```

---

## Example Prediction

Input:

```text
The movie was fantastic. The acting was brilliant and the story was emotional.
```

Output:

```text
Positive Review
Confidence: 95%
```

---

## Future Improvements

- Add Naive Bayes and SVM model comparison
- Add deep learning model using LSTM or BERT
- Add word cloud visualization
- Deploy app on Streamlit Cloud
- Add user review history
- Add batch review prediction from CSV

---

## Author

Hamzah Jawad