import os
import re
import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("model", exist_ok=True)

ds = load_dataset("imdb")

train_df = pd.DataFrame(ds["train"])
test_df = pd.DataFrame(ds["test"])

CLEANTEXT_RE_HTML = re.compile(r"<.*?>")
CLEANTEXT_RE_NONALPHA = re.compile(r"[^a-zA-Z]")

def clean_text(s: str) -> str:
    s = s.lower()
    s = CLEANTEXT_RE_HTML.sub(" ", s)
    s = CLEANTEXT_RE_NONALPHA.sub(" ", s)
    return s

train_df["clean_text"] = train_df["text"].apply(clean_text)
test_df["clean_text"] = test_df["text"].apply(clean_text)

vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df ["clean_text"])
X_test = vectorizer.transform(test_df["clean_text"])
y_train = test_df["label"].values
y_test = test_df["label"].values

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"[TRAIN] Test Accuracy: {acc:.4f}")
print("[TRAIN] Classification Report: \n" + classification_report(y_test, y_pred))

MODEL_PATH = os.path.join("model", "sentiment_model.pkl")
VEC_PATH = os.path.join("model", "tfidf_vectorizer.pkl")

joblib.dump(model, MODEL_PATH)
joblib.dump(vectorizer, VEC_PATH)