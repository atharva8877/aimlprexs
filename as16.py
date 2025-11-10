# Apply the Naïve Bayes algorithm to a real-world classification problem such as email spam detection, sentiment analysis, or disease diagnosis. Train and test the model, then evaluate its performance using a Confusion Matrix and related metrics such as accuracy, precision, recall, and F1-score.
import pandas as pd
import numpy as np
import re
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Load dataset (using sentiment analysis as example)
df = pd.read_csv('aiml data set/sentiment_analysis_16_17.csv')
print(df.head())
df.dropna(inplace=True)

# Basic text cleaning
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df['clean_text'] = df['text'].apply(preprocess)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['sentiment'], test_size=0.2, random_state=42
)

# Build vocabulary and calculate word frequencies per class
class_word_counts = defaultdict(lambda: defaultdict(int))
class_counts = defaultdict(int)
vocab = set()

for text, sentiment in zip(X_train, y_train):
    class_counts[sentiment] += 1
    words = text.split()
    for word in words:
        vocab.add(word)
        class_word_counts[sentiment][word] += 1

# Total words per class
total_words_in_class = {sentiment: sum(class_word_counts[sentiment].values()) for sentiment in class_counts}

# Calculate prior probabilities
total_docs = len(X_train)
priors = {sentiment: class_counts[sentiment] / total_docs for sentiment in class_counts}

# Function to predict using Laplace smoothing
def predict(text):
    words = text.split()
    class_scores = {}

    for sentiment in class_counts:
        log_prob = np.log(priors[sentiment])

        for word in words:
            word_freq = class_word_counts[sentiment][word] + 1
            total = total_words_in_class[sentiment] + len(vocab)
            log_prob += np.log(word_freq / total)
        class_scores[sentiment] = log_prob

    return max(class_scores, key=class_scores.get)

# Test predictions
y_pred = [predict(text) for text in X_test]

# Evaluate
conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("Confusion Matrix:\n", conf_matrix)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
