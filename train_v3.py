"""
train_v3.py - Adds diverse-topic supplemental data to train_v2's pipeline.

WHY THIS EXISTS
----------------
train_v2 fixed the obvious leakage (Reuters datelines, blog image credits)
but a subtler leakage remained: the ORIGINAL dataset is ~100% political
news from 2016-2017. Real = Reuters wire style. Fake = partisan blog
style. The model learns "does this look like formal wire-service
phrasing" rather than "is this actually true" - so real headlines about
tech, business, sports etc. that aren't written in that specific style
get misclassified as Fake.

WHAT THIS SCRIPT DOES DIFFERENTLY
-----------------------------------
Blends in ~300 diverse-topic real/fake examples (tech, business, sports,
health, entertainment - see generate_supplement.py) at higher sampling
weight, so the model sees credibility signals (sensational language,
absurd claims, unverifiable authority) across many topics, not just
political wire-vs-blog formatting.
"""

import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import os

print("Loading data...")
df_fake = pd.read_csv("Fake.csv")
df_real = pd.read_csv("True.csv")
df_fake['label'] = 1
df_real['label'] = 0

sup_real = pd.read_csv("supplement_real.csv")
sup_fake = pd.read_csv("supplement_fake.csv")
sup_real['label'] = 0
sup_fake['label'] = 1

# Oversample supplement ~15x so it's a meaningful fraction of training
# data (diverse topics would otherwise be drowned out by ~45k political
# articles).
OVERSAMPLE = 15
sup_real = pd.concat([sup_real] * OVERSAMPLE, ignore_index=True)
sup_fake = pd.concat([sup_fake] * OVERSAMPLE, ignore_index=True)

df = pd.concat([df_fake, df_real, sup_real, sup_fake]).sample(frac=1, random_state=42).reset_index(drop=True)

df['content'] = df['title'].fillna('') + " " + df['text'].fillna('')
df = df[['content', 'label']]
df.dropna(inplace=True)
df = df[df['content'].str.strip() != '']

print(f"Total articles (incl. oversampled supplement): {len(df)}")
print(f"Fake: {df['label'].sum()} | Real: {len(df) - df['label'].sum()}")

DATELINE_RE = re.compile(
    r'^[A-Za-z][A-Za-z\.\,\s/\-]{0,60}\(reuters\)\s*-\s*',
    re.IGNORECASE
)
BLOG_ARTIFACT_RE = re.compile(
    r'(featured image|image via|getty images|21st century wire|'
    r'pic\.twitter\.com/\S+|photo by [a-z\.\s]+)',
    re.IGNORECASE
)

def clean_text(text):
    text = DATELINE_RE.sub('', text)
    text = BLOG_ARTIFACT_RE.sub('', text)
    text = text.lower()
    text = re.sub(r'\breuters\b', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Cleaning text...")
df['content'] = df['content'].apply(clean_text)
df = df[df['content'].str.len() > 20]

X_train, X_test, y_train, y_test = train_test_split(
    df['content'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

print("Applying TF-IDF...")
tfidf = TfidfVectorizer(
    max_features=20000,
    stop_words='english',
    ngram_range=(1, 2),
    max_df=0.7,
    min_df=3
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Training model...")
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc * 100:.2f}%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))

print("\n" + "=" * 60)
print("STRESS TEST - modern, non-political headlines")
print("=" * 60)

stress_set = [
    ("Apple announces new iPhone with improved battery life at annual event", "Real"),
    ("Local school district approves new curriculum for next academic year", "Real"),
    ("Stock market closes higher today amid positive earnings reports", "Real"),
    ("Company reports quarterly earnings that beat analyst expectations", "Real"),
    ("The city council voted on Tuesday to approve a new budget for road repairs", "Real"),
    ("SHOCKING: Doctors hate this one weird trick to lose belly fat overnight", "Fake"),
    ("Aliens have secretly replaced world leaders, insider claims", "Fake"),
    ("This simple household item can cure any disease, big pharma silent", "Fake"),
    ("BREAKING: Local mayor caught on camera admitting he eats babies for breakfast", "Fake"),
    ("Scientists confirm the moon is actually a hologram projected by aliens", "Fake"),
]

for text, expected in stress_set:
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = max(proba) * 100
    label = "Fake" if pred == 1 else "Real"
    marker = "OK " if label == expected else "XX "
    print(f"{marker}expected={expected:<4} got={label:<4} ({confidence:5.2f}%)  {text[:70]}")

os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/model_v3.pkl", "wb"))
pickle.dump(tfidf, open("model/tfidf_v3.pkl", "wb"))
print("\nSaved model_v3.pkl and tfidf_v3.pkl in /model folder")
