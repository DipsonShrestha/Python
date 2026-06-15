# Module 7: Real-World Projects - Project 4
# Sentiment Analysis on Movie Reviews

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns

print("=" * 60)
print("PROJECT 4: SENTIMENT ANALYSIS")
print("=" * 60)

# ====================================================
# === 1. CREATE MOVIE REVIEW DATASET ===
# ====================================================
print("\n1. CREATING DATASET")
print("-" * 60)

# Sample movie reviews
reviews = [
    ("This movie was amazing! I loved every minute of it.", 1),
    ("Terrible film. Complete waste of time.", 0),
    ("Outstanding performances from the cast.", 1),
    ("Boring and predictable. Not worth watching.", 0),
    ("Great storyline and excellent cinematography!", 1),
    ("One of the worst movies I've seen.", 0),
    ("Incredibly entertaining and well-directed.", 1),
    ("Poorly written with bad acting.", 0),
    ("A masterpiece! Absolutely brilliant.", 1),
    ("Disappointing and confusing plot.", 0),
    ("Beautiful visuals and emotional depth.", 1),
    ("Dull and uninspiring.", 0),
    ("Fantastic adventure movie!", 1),
    ("Couldn't finish watching it.", 0),
    ("Best movie of the year!", 1),
    ("Waste of my money and time.", 0),
    ("Brilliant direction and great acting.", 1),
    ("Utterly awful. Regret watching.", 0),
    ("Absolutely captivating from start to finish.", 1),
    ("Boring, slow, and forgettable.", 0),
]

df_reviews = pd.DataFrame(reviews, columns=['review', 'sentiment'])
df_reviews['sentiment_label'] = df_reviews['sentiment'].map({0: 'Negative', 1: 'Positive'})

print(f"Total reviews: {len(df_reviews)}")
print(f"Positive reviews: {(df_reviews['sentiment'] == 1).sum()}")
print(f"Negative reviews: {(df_reviews['sentiment'] == 0).sum()}")

# ====================================================
# === 2. TEXT PREPROCESSING ===
# ====================================================
print("\n2. TEXT PREPROCESSING")
print("-" * 60)

def preprocess_text(text):
    """Clean and preprocess text"""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-z\s]', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

df_reviews['processed_review'] = df_reviews['review'].apply(preprocess_text)

print("Sample processed reviews:")
for i in range(3):
    print(f"  Original: {df_reviews['review'].iloc[i]}")
    print(f"  Processed: {df_reviews['processed_review'].iloc[i]}\n")

# ====================================================
# === 3. FEATURE EXTRACTION ===
# ====================================================
print("\n3. FEATURE EXTRACTION")
print("-" * 60)

# TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer(max_features=50, stop_words='english')
X_tfidf = tfidf_vectorizer.fit_transform(df_reviews['processed_review'])

print(f"TF-IDF matrix shape: {X_tfidf.shape}")
print(f"Features (vocabulary size): {len(tfidf_vectorizer.get_feature_names_out())}")

# Get feature names
feature_names = tfidf_vectorizer.get_feature_names_out()
print(f"\nSample features: {feature_names[:20]}")

# ====================================================
# === 4. TRAIN-TEST SPLIT ===
# ====================================================
print("\n4. TRAIN-TEST SPLIT")
print("-" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, df_reviews['sentiment'], test_size=0.3, random_state=42, stratify=df_reviews['sentiment']
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"Training set sentiment distribution: {np.bincount(y_train.toarray().flatten())}")

# ====================================================
# === 5. NAIVE BAYES CLASSIFIER ===
# ====================================================
print("\n5. NAIVE BAYES CLASSIFIER")
print("-" * 60)

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, y_pred_nb)
nb_precision = precision_score(y_test, y_pred_nb, zero_division=0)
nb_recall = recall_score(y_test, y_pred_nb, zero_division=0)
nb_f1 = f1_score(y_test, y_pred_nb, zero_division=0)

print(f"Accuracy: {nb_accuracy:.4f}")
print(f"Precision: {nb_precision:.4f}")
print(f"Recall: {nb_recall:.4f}")
print(f"F1-Score: {nb_f1:.4f}")

# ====================================================
# === 6. LOGISTIC REGRESSION ===
# ====================================================
print("\n6. LOGISTIC REGRESSION")
print("-" * 60)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, y_pred_lr)
lr_precision = precision_score(y_test, y_pred_lr, zero_division=0)
lr_recall = recall_score(y_test, y_pred_lr, zero_division=0)
lr_f1 = f1_score(y_test, y_pred_lr, zero_division=0)

print(f"Accuracy: {lr_accuracy:.4f}")
print(f"Precision: {lr_precision:.4f}")
print(f"Recall: {lr_recall:.4f}")
print(f"F1-Score: {lr_f1:.4f}")

# ====================================================
# === 7. RANDOM FOREST CLASSIFIER ===
# ====================================================
print("\n7. RANDOM FOREST CLASSIFIER")
print("-" * 60)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train.toarray(), y_train.values.ravel())

y_pred_rf = rf_model.predict(X_test.toarray())
rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_precision = precision_score(y_test, y_pred_rf, zero_division=0)
rf_recall = recall_score(y_test, y_pred_rf, zero_division=0)
rf_f1 = f1_score(y_test, y_pred_rf, zero_division=0)

print(f"Accuracy: {rf_accuracy:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall: {rf_recall:.4f}")
print(f"F1-Score: {rf_f1:.4f}")

# ====================================================
# === 8. MODEL COMPARISON ===
# ====================================================
print("\n8. MODEL COMPARISON")
print("-" * 60)

results = pd.DataFrame({
    'Model': ['Naive Bayes', 'Logistic Regression', 'Random Forest'],
    'Accuracy': [nb_accuracy, lr_accuracy, rf_accuracy],
    'Precision': [nb_precision, lr_precision, rf_precision],
    'Recall': [nb_recall, lr_recall, rf_recall],
    'F1-Score': [nb_f1, lr_f1, rf_f1]
}).sort_values('F1-Score', ascending=False)

print(results)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(results['Model'], results['Accuracy'], alpha=0.7, color='skyblue')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Model Accuracy Comparison', fontweight='bold')
axes[0].set_ylim(0, 1)
axes[0].grid(True, alpha=0.3, axis='y')
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')

axes[1].bar(results['Model'], results['F1-Score'], alpha=0.7, color='lightcoral')
axes[1].set_ylabel('F1-Score')
axes[1].set_title('Model F1-Score Comparison', fontweight='bold')
axes[1].set_ylim(0, 1)
axes[1].grid(True, alpha=0.3, axis='y')
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.show()

# ====================================================
# === 9. CONFUSION MATRIX ===
# ====================================================
print("\n9. CONFUSION MATRIX ANALYSIS")
print("-" * 60)

cm_lr = confusion_matrix(y_test, y_pred_lr)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues',
           xticklabels=['Negative', 'Positive'],
           yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix - Logistic Regression', fontsize=12, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# ====================================================
# === 10. SENTIMENT PREDICTION ===
# ====================================================
print("\n10. SENTIMENT PREDICTION ON NEW REVIEWS")
print("-" * 60)

new_reviews = [
    "This movie is fantastic!",
    "Absolutely terrible and boring.",
    "Amazing story with great actors."
]

for review in new_reviews:
    processed = preprocess_text(review)
    vectorized = tfidf_vectorizer.transform([processed])
    prediction = lr_model.predict(vectorized)[0]
    confidence = lr_model.predict_proba(vectorized)[0][prediction]
    
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"\nReview: {review}")
    print(f"Sentiment: {sentiment} (confidence: {confidence:.2%})")

print("\n" + "=" * 60)
print("PROJECT 4 COMPLETE")
print("=" * 60)
