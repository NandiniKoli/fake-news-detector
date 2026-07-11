# 🔍 Fake News Detection System

A machine learning web application that classifies news articles as **Real** or **Fake** using Natural Language Processing (NLP) and a trained classifier — built with Python, Flask, and Scikit-learn.

---

## 🖥️ Demo

![Fake News Detector UI](screenshot.png)

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.x |
| ML Model | Passive-Aggressive Classifier |
| NLP | TF-IDF Vectorization |
| Backend | Flask REST API |
| Frontend | HTML, CSS, JavaScript |
| Libraries | Scikit-learn, Pandas, NumPy |
| Tools | Git, VS Code, Pickle |

---

## 🧠 How It Works

1. **Dataset** — Trained on the [Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) containing ~44,000 news articles
2. **Preprocessing** — Combined title + article text, removed stopwords, cleaned data
3. **TF-IDF Vectorization** — Converted raw text into numerical feature vectors (5000 features)
4. **Model** — Passive-Aggressive Classifier trained on 80% data, tested on 20%
5. **Accuracy** — Achieved **93%+** accuracy on test set
6. **API** — Flask REST API accepts news text and returns prediction + confidence score
7. **Frontend** — Clean dark-themed UI where users paste articles and get instant results

---

## 📁 Project Structure

```
fake-news-detector/
├── templates/
│   └── index.html        # Frontend UI
├── model/
│   ├── model.pkl         # Trained ML model
│   └── tfidf.pkl         # TF-IDF vectorizer
├── Fake.csv              # Fake news dataset
├── True.csv              # Real news dataset
├── train.py              # Model training script
├── app.py                # Flask application
├── requirements.txt      # Dependencies
└── README.md
```

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/NandiniKoli/fake-news-detector.git
cd fake-news-detector
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset
Download [Fake.csv and True.csv](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) from Kaggle and place them in the root folder.

### 5. Train the model
```bash
python train.py
```

### 6. Run the app
```bash
python app.py
```

### 7. Open in browser
```
http://127.0.0.1:5000
```

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 93%+ |
| Algorithm | Passive-Aggressive Classifier |
| Features | TF-IDF (5000 features) |
| Train/Test Split | 80% / 20% |
| Dataset Size | ~44,000 articles |

---

## 💡 Key Learnings & Limitations

- TF-IDF does not capture word order or semantic meaning — a transformer-based model like BERT would perform better
- Model was trained on 2016-17 data, so modern tech/AI terminology may reduce accuracy on recent news
- Future improvement: retrain with recent datasets and integrate BERT for semantic understanding

---

## 📜 Requirements

```
flask
pandas
scikit-learn
numpy
```

---

## 👩‍💻 Author

**Nandini Koli**
- GitHub: [@NandiniKoli](https://github.com/NandiniKoli)
- LinkedIn: [linkedin.com/in/nandini-koli](https://linkedin.com/in/nandini-koli)

---

⭐ If you found this useful, give it a star!
