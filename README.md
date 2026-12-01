# Sentiment Analysis of Product Reviews

An end-to-end Machine Learning project that classifies product reviews into **Positive**, **Negative**, and **Neutral** sentiments, complete with model comparison, visualizations, and an interactive **Streamlit** web app.

## Dataset
- **Dataset:** `Dataset-SA.csv` (205,052 product reviews with `Review`, `Summary`, `Rate`, and `Sentiment` columns)
- **Sentiment Distribution:** ~81.24% Positive, ~13.77% Negative, ~4.99% Neutral

## Steps Performed
1. Explored the dataset, checked class counts, and handled missing values.
2. Combined `Review` and `Summary`, converted text to lowercase, removed punctuation/numbers, and removed English stop words.
3. Converted cleaned text into numerical features using **TF-IDF** (`max_features=5000`).
4. Split data into **80% training** and **20% testing** sets using stratified sampling.
5. Trained and evaluated **Logistic Regression** and **Multinomial Naive Bayes** using accuracy, precision, recall, F1-score, and a confusion matrix.
6. Built an interactive **Streamlit** web app (`app.py`) for real-time sentiment predictions.

## Results (Test Set)
- **Logistic Regression:** `93.01%` accuracy
- **Multinomial Naive Bayes:** `91.41%` accuracy

## How to Run Locally
1. Install the required libraries:
   ```bash
   pip install -r requirements.txt