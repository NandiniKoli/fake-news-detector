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

# ─── 4. Clean Text ──────────────────────────────────────────
# Removes patterns that act as "shortcuts" (e.g. Reuters bylines that
# leak the label) and normalizes text for better generalization.
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\(reuters\)', '', text)               # remove Reuters tag
    text = re.sub(r'^[a-z\s]+\(reuters\) -', '', text)     # remove dateline+source
    text = re.sub(r'https?://\S+|www\.\S+', '', text)      # remove URLs
    text = re.sub(r'<.*?>+', '', text)                      # remove HTML tags
    text = re.sub(r'\d+', '', text)                         # remove numbers
    text = re.sub(f"[{re.escape(string.punctuation)}]", '', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()                # collapse whitespace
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
print(f"\n✅ Test Accuracy: {acc * 100:.2f}%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))

# Optional: 5-fold cross validation for a more reliable estimate
print("Running 5-fold cross-validation (this may take a moment)...")
cv_scores = cross_val_score(model, X_train_tfidf, y_train, cv=5, n_jobs=-1)
print(f"CV Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

# ─── 9. Save Model & Vectorizer ─────────────────────────────
os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(tfidf, open("model/tfidf.pkl", "wb"))
print("\n✅ model.pkl and tfidf.pkl saved in /model folder!")
