"""
train_v2.py - Improved training script

WHY THIS EXISTS
---------------
The original train.py achieves ~99% test accuracy, but most of that accuracy
comes from "shortcut" features that leak the label rather than reflecting
genuine fake-vs-real writing patterns:

  - 87% of REAL articles begin with a wire-service dateline like
    "WASHINGTON (Reuters) -" / "LONDON (Reuters) -" etc. 0% of FAKE
    articles have this.
  - "Featured Image", "Image via", "Getty Images", "pic.twitter.com",
    "21st Century Wire", "Photo by ..." appear almost exclusively in
    FAKE articles (blog/social-media formatting artifacts).
  - The dataset's REAL articles are 100% Reuters; FAKE articles are
    essentially never Reuters.

A model trained on this data mostly learns "does this look like a Reuters
wire story or a partisan blog post" - NOT "is this claim true."

WHAT THIS SCRIPT DOES DIFFERENTLY
----------------------------------
1. Strips the full leading dateline pattern (e.g. "WASHINGTON (Reuters) -",
   "EVERETT, Washington/WASHINGTON (Reuters) -"), not just the word
   "Reuters".
2. Removes "Reuters" anywhere in the text.
3. Removes fake-only blog/social artifacts: "Featured Image", "Image via",
   "Getty Images", "pic.twitter.com/...", "21st Century Wire",
   "Photo by ...".
4. Evaluates on a small hand-written "stress test" set of sentences that
   are NOT from the dataset, to sanity-check generalization on
   everyday/modern text.

This will likely REDUCE the reported test accuracy (because we're removing
the shortcuts that inflated it) but should produce a model that generalizes
better to text that doesn't look like a 2017 Reuters/partisan-blog article.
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

# ─── 1. Load Data ───────────────────────────────────────────
print("Loading data...")
df_fake = pd.read_csv("Fake.csv")
df_real = pd.read_csv("True.csv")

df_fake['label'] = 1   # 1 = Fake
df_real['label'] = 0   # 0 = Real

# ─── 2. Merge & Shuffle ─────────────────────────────────────
df = pd.concat([df_fake, df_real]).sample(frac=1, random_state=42).reset_index(drop=True)

# ─── 3. Combine title + text ────────────────────────────────
df['content'] = df['title'].fillna('') + " " + df['text'].fillna('')
df = df[['content', 'label']]
df.dropna(inplace=True)
df = df[df['content'].str.strip() != '']

print(f"Total articles: {len(df)}")
print(f"Fake: {df['label'].sum()} | Real: {len(df) - df['label'].sum()}")

# ─── 4. Clean Text (anti-leakage version) ───────────────────
# Removes dataset-specific "shortcut" patterns that leak the label,
# in addition to standard normalization.

# Matches leading datelines like:
#   "WASHINGTON (Reuters) - "
#   "LONDON (Reuters) - "
#   "EVERETT, Washington/WASHINGTON (Reuters) - "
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
    # Strip leading wire-service dateline BEFORE lowercasing (regex needs case)
    text = DATELINE_RE.sub('', text)
    # Strip fake-only blog/social artifacts
    text = BLOG_ARTIFACT_RE.sub('', text)

    text = text.lower()
    text = re.sub(r'\breuters\b', '', text)                 # remove any remaining "Reuters" mentions
    text = re.sub(r'https?://\S+|www\.\S+', '', text)       # remove URLs
    text = re.sub(r'<.*?>+', '', text)                       # remove HTML tags
    text = re.sub(r'\d+', '', text)                          # remove numbers
    text = re.sub(f"[{re.escape(string.punctuation)}]", '', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()                 # collapse whitespace
    return text

print("Cleaning text...")
df['content'] = df['content'].apply(clean_text)
df = df[df['content'].str.len() > 20]  # drop near-empty rows

# ─── 5. Train/Test Split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['content'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# ─── 6. TF-IDF Vectorization ────────────────────────────────
print("Applying TF-IDF...")
tfidf = TfidfVectorizer(
    max_features=20000,
    stop_words='english',
    ngram_range=(1, 2),
    max_df=0.7,
    min_df=3
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ─── 7. Train Model ─────────────────────────────────────────
print("Training model...")
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_tfidf, y_train)

# ─── 8. Evaluate ────────────────────────────────────────────
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc * 100:.2f}%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))

# Optional: 5-fold cross validation for a more reliable estimate
print("Running 5-fold cross-validation (this may take a moment)...")
cv_scores = cross_val_score(model, X_train_tfidf, y_train, cv=5, n_jobs=-1)
print(f"CV Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

# ─── 9. Stress Test (hand-written, NOT from dataset) ────────
print("\n" + "=" * 60)
print("STRESS TEST - sentences not from the training dataset")
print("=" * 60)

stress_set = [
    ("The city council voted on Tuesday to approve a new budget "
     "for road repairs, allocating funds to fix potholes across "
     "several neighborhoods over the next six months.", "Real"),

    ("Heavy rainfall is expected across the region this weekend, "
     "with meteorologists warning of possible flooding in low-lying "
     "areas. Residents are advised to avoid unnecessary travel.", "Real"),

    ("Tech company unveils new AI model capable of generating "
     "realistic video from text prompts, sparking debate among "
     "researchers about potential misuse for creating deepfakes.", "Real"),

    ("President signs new infrastructure bill into law. The "
     "legislation includes funding for roads, bridges, and public "
     "transit projects across the country.", "Real"),

    ("You wont believe what this celebrity said about vaccines "
     "that has doctors FURIOUS! Share before this gets taken down "
     "by the mainstream media!", "Fake"),

    ("Scientists confirm the moon is actually a hologram projected "
     "by aliens to control human behavior, leaked documents reveal "
     "shocking truth governments have hidden for decades.", "Fake"),

    ("BREAKING: Local mayor caught on camera admitting he eats "
     "babies for breakfast, sources say this changes everything.", "Fake"),
]

for text, expected in stress_set:
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = max(proba) * 100
    label = "Fake" if pred == 1 else "Real"
    marker = "OK " if label == expected else "XX "
    print(f"{marker}expected={expected:<4} got={label:<4} ({confidence:5.2f}%)  {text[:70]}...")

# ─── 10. Save Model & Vectorizer ─────────────────────────────
os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/model_v2.pkl", "wb"))
pickle.dump(tfidf, open("model/tfidf_v2.pkl", "wb"))
print("\nSaved model_v2.pkl and tfidf_v2.pkl in /model folder")
print("(Original model.pkl / tfidf.pkl left untouched for comparison)")
