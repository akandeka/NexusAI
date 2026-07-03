import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import csv

def load_data(true_path, fake_path):
    print("Loading datasets...")
    data = []
    labels = []
    
    # Read True
    with open(true_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = row.get('title', '')
            text = row.get('text', '')
            content = (title + " " + text).strip()
            if content:
                data.append(content)
                labels.append(1)
                
    # Read Fake
    with open(fake_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = row.get('title', '')
            text = row.get('text', '')
            content = (title + " " + text).strip()
            if content:
                data.append(content)
                labels.append(0)
                
    return data, labels

def train_and_save_model(X, y, model_path, vectorizer_path):
    print("Extracting features (TF-IDF)...")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    
    # Fit and transform training data, transform testing data
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("Training Logistic Regression model...")
    # Initialize and train the model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Saving model and vectorizer...")
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Saved model to {model_path}")
    print(f"Saved vectorizer to {vectorizer_path}")

if __name__ == "__main__":
    true_csv = "True.csv"
    fake_csv = "Fake.csv"
    model_out = "fake_news_model.pkl"
    vec_out = "tfidf_vectorizer.pkl"
    
    if not os.path.exists(true_csv) or not os.path.exists(fake_csv):
        print(f"Error: {true_csv} or {fake_csv} not found in the current directory.")
        exit(1)
        
    X, y = load_data(true_csv, fake_csv)
    train_and_save_model(X, y, model_out, vec_out)
