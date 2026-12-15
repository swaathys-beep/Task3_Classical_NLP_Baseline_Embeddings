import re
import pandas as pd
import numpy as np

from datasets import load_dataset

# Load Emotion dataset
dataset = load_dataset("dair-ai/emotion")

# Use the training split
df = pd.DataFrame(dataset["train"])

# Keep the required columns
df = df[["text", "label"]]

# Display dataset information
print("===== DATASET INFORMATION =====")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Samples:")
print(df.head())

# Display class distribution
print("\n===== CLASS DISTRIBUTION =====")
print(df["label"].value_counts().sort_index())

# Emotion label names
emotion_names = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

df["emotion"] = df["label"].apply(
    lambda x: emotion_names[x]
)

print("\nEmotion Categories:")
print(df["emotion"].value_counts())
# Text cleaning function
def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply text cleaning
df["clean_text"] = df["text"].apply(clean_text)

# Tokenization
df["tokens"] = df["clean_text"].apply(
    lambda text: text.split()
)

print("\n===== TEXT PREPROCESSING =====")

print("\nOriginal Text:")
print(df["text"].iloc[0])

print("\nCleaned Text:")
print(df["clean_text"].iloc[0])

print("\nTokens:")
print(df["tokens"].iloc[0])

print("\nTotal Processed Samples:", len(df))
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# Create TF-IDF + Logistic Regression pipeline
tfidf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
tfidf_pipeline.fit(X_train, y_train)

# Predictions
y_pred = tfidf_pipeline.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n===== TF-IDF BASELINE RESULTS =====")
print("Accuracy:", round(accuracy, 4))
print("Macro F1 Score:", round(macro_f1, 4))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_pred,
    target_names=emotion_names
))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))
# Get TF-IDF feature names
feature_names = tfidf_pipeline.named_steps["tfidf"].get_feature_names_out()

# Get Logistic Regression coefficients
coefficients = tfidf_pipeline.named_steps["classifier"].coef_

print("\n===== TOP 10 IMPORTANT WORDS PER EMOTION =====")

for index, emotion in enumerate(emotion_names):

    # Get top 10 word indices
    top_indices = np.argsort(coefficients[index])[-10:][::-1]

    top_words = feature_names[top_indices]

    print(f"\n{emotion.upper()}:")

    for word in top_words:
        print(word)
        # ===== GLOVE WORD EMBEDDINGS =====

import gensim.downloader as api

print("\n===== LOADING GLOVE EMBEDDINGS =====")

glove = api.load("glove-wiki-gigaword-50")

print("GloVe model loaded successfully!")
print("Vocabulary Size:", len(glove))
print("Vector Dimensions:", glove.vector_size)
# ===== WORD SIMILARITY =====

print("\n===== TOP 5 SIMILAR WORDS =====")

print("\nWords similar to 'computer':")
print(glove.most_similar("computer", topn=5))

print("\nWords similar to 'happy':")
print(glove.most_similar("happy", topn=5))


# ===== WORD ANALOGY =====

print("\n===== WORD ANALOGY =====")

result = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=5
)

print("king - man + woman = ?")
print(result)
# ===== SENTENCE EMBEDDINGS =====

def sentence_vector(text, embeddings):
    words = text.split()

    vectors = [
        embeddings[word]
        for word in words
        if word in embeddings
    ]

    if len(vectors) == 0:
        return np.zeros(embeddings.vector_size)

    return np.mean(vectors, axis=0)


# Convert all sentences into vectors
X_embeddings = np.vstack(
    df["clean_text"].apply(
        lambda text: sentence_vector(text, glove)
    )
)

print("\n===== SENTENCE EMBEDDINGS =====")
print("Embedding Matrix Shape:", X_embeddings.shape)
print("First Sentence Vector:")
print(X_embeddings[0])
# ===== GLOVE EMBEDDING CLASSIFIER =====

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Use the same train-test split as TF-IDF
X_embed_train = X_embeddings[X_train.index.to_numpy()]
X_embed_test = X_embeddings[X_test.index.to_numpy()]

glove_model = LogisticRegression(max_iter=1000)

glove_model.fit(X_embed_train, y_train)

glove_predictions = glove_model.predict(X_embed_test)

glove_accuracy = accuracy_score(y_test, glove_predictions)

glove_macro_f1 = f1_score(
    y_test,
    glove_predictions,
    average="macro"
)

print("\n===== GLOVE CLASSIFIER RESULTS =====")
print("Accuracy:", round(glove_accuracy, 4))
print("Macro F1 Score:", round(glove_macro_f1, 4))


# ===== MODEL COMPARISON =====

print("\n===== TF-IDF VS GLOVE COMPARISON =====")

print("TF-IDF Accuracy:", round(accuracy, 4))
print("GloVe Accuracy:", round(glove_accuracy, 4))

print("TF-IDF Macro F1:", round(macro_f1, 4))
print("GloVe Macro F1:", round(glove_macro_f1, 4))