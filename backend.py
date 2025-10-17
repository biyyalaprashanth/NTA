from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn import svm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

app = Flask(__name__)

# Dataset preprocessing
def preprocess(filepath):
    dataset = pd.read_csv(filepath)
    dataset.fillna(0, inplace=True)
    
    # Encode string labels to numbers
    le = LabelEncoder()
    dataset['class1'] = le.fit_transform(dataset['class1'].astype(str))
    
    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values
    
    # Normalize the features
    X = normalize(X)
    
    return train_test_split(X, y, test_size=0.2)

# Train and evaluate a model
def evaluate(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred, average='macro') * 100, 2),
        "recall": round(recall_score(y_test, y_pred, average='macro') * 100, 2),
        "f1": round(f1_score(y_test, y_pred, average='macro') * 100, 2)
    }

@app.route("/train", methods=["POST"])
def train():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400
    
    os.makedirs("uploads", exist_ok=True)
    path = os.path.join("uploads", file.filename)
    file.save(path)

    X_train, X_test, y_train, y_test = preprocess(path)

    results = {
        "KNN": evaluate(KNeighborsClassifier(n_neighbors=2), X_train, X_test, y_train, y_test),
        "NaiveBayes": evaluate(GaussianNB(), X_train, X_test, y_train, y_test),
        "DecisionTree": evaluate(DecisionTreeClassifier(), X_train, X_test, y_train, y_test),
        "SVM": evaluate(svm.SVC(), X_train, X_test, y_train, y_test)
    }
    return jsonify(results)

if __name__ == "__main__":
    app.run(debug=True)
