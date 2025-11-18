# Amazon Review Sentiment Classifier

A simple end-to-end sentiment analysis pipeline built using the **Amazon Reviews Dataset**.  
It preprocesses review text, extracts TF-IDF features, trains a Logistic Regression model, and evaluates its performance.

---

## 🚀 Features
- Clean & preprocess Amazon review text  
- Convert text into TF-IDF vectors  
- Train Logistic Regression classifier  
- Evaluate using accuracy, precision, recall, F1-score  
- Modular code structure for easy extension (e.g., BERT / Transformers)

---

## 📁 Project Structure
amazon-review-classifier/
│
├── README.md
├── requirements.txt
├── data/
│ ├── raw/ # put original amazon review csv here
│ └── processed/ # auto-generated train/test splits
├── src/
│ ├── preprocess.py
│ ├── features.py
│ ├── train.py
│ ├── evaluate.py
│ └── utils.py
├── models/ # saved models (ignored in git)
└── notebooks/ # optional EDA notebooks


---

## 🔧 Installation
```bash
pip install -r requirements.txt
python src/preprocess.py \
    --input data/raw/amazon_reviews.csv \
    --out_dir data/processed
python src/train.py \
    --data_dir data/processed \
    --model_out models/model.joblib
python src/evaluate.py \
    --data_dir data/processed \
    --model models/model.joblib \
    --vectorizer models/tfidf_vectorizer.joblib
