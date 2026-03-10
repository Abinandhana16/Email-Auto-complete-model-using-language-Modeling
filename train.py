# train.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense
from tensorflow.keras.utils import to_categorical
import pickle
import re

# ==========================================
# 1. DATA PREPROCESSING
# ==========================================
print("Starting Data Preprocessing...")

# Sample dataset for demonstration. 
# For a larger scope, you would load the Enron dataset from a CSV file here.
text_data = """
Dear Sir I am writing to inform you about the project status.
Please let me know if you need any further information.
Thank you for your email regarding the meeting tomorrow.
I look forward to hearing from you soon.
Please find attached the document you requested.
If you have any questions, please feel free to contact me.
I hope this email finds you well.
Could you please provide an update on the progress?
We are pleased to inform you that your application has been accepted.
"""

# Text cleaning: lowercasing and removing punctuation
def clean_text(text):
    text = text.lower()  # Lowercasing makes the model case-insensitive
    text = re.sub(r'[^a-z\s]', '', text)  # Keep only lowercase letters and spaces
    return text

cleaned_text = clean_text(text_data)
# Split the text into lines/sentences
corpus = cleaned_text.split('\n')
# Remove any empty strings from the list
corpus = [sentence.strip() for sentence in corpus if sentence.strip() != '']

# Tokenization: Convert text words into numerical integer IDs
tokenizer = Tokenizer()
tokenizer.fit_on_texts(corpus)

# Vocabulary creation
# We add +1 because Keras word_index starts from 1, and 0 is reserved for padding
total_words = len(tokenizer.word_index) + 1 
print(f"Total vocabulary size: {total_words} words")

# Sequence generation for language modeling
# We break down each sentence into incremental n-grams.
# E.g., "I am writing" -> ["I am"], ["I am writing"]
input_sequences = []
for line in corpus:
    # Convert words to numbers
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

# Padding sequences
# The model requires all input sequences to be of the exact same length
max_sequence_len = max([len(seq) for seq in input_sequences])
print(f"Maximum sequence length: {max_sequence_len}")
# We pad with zeros at the beginning (pre-padding)
input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))

# Feature and Label split
# X contains all words except the last word in the sequence
X = input_sequences[:,:-1]
# y contains the last word that the model needs to predict
labels = input_sequences[:,-1]

# Convert labels to one-hot encoded matrix for the Softmax output layer
y = to_categorical(labels, num_classes=total_words)

print("Data Preprocessing Complete.\n")

# ==========================================
# 2. MODEL BUILDING (Stacked Bidirectional RNN)
# ==========================================
print("Building the Stacked Bidirectional RNN Model...")

model = Sequential()

# 1. Embedding Layer
# Maps each integer ID to a dense vector of size 64.
model.add(Embedding(input_dim=total_words, output_dim=64, input_length=max_sequence_len-1))

# 2. First Bidirectional LSTM Layer
# return_sequences=True is CRITICAL for stacked architecture so the next LSTM gets sequence data
model.add(Bidirectional(LSTM(64, return_sequences=True)))

# 3. Second Bidirectional LSTM Layer
# This makes it a "Stacked" architecture.
# return_sequences=False because we only need the final summarized context for prediction.
model.add(Bidirectional(LSTM(64)))

# 4. Dense Output Layer
# Softmax generates a probability distribution over our entire vocabulary
model.add(Dense(total_words, activation='softmax'))

# Compile the model
# categorical_crossentropy is used for multi-class classification (predicting 1 word out of vocabulary)
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Print model architecture summary
model.summary()

# ==========================================
# 3. MODEL TRAINING & SAVING
# ==========================================
print("\nStarting Model Training...")

# Train the language model
# We track Accuracy and Loss for model evaluation metrics
history = model.fit(X, y, epochs=100, verbose=1)

# Save the trained model to a file so we can load it in our Flask app
model.save('email_model.keras')

# Save the tokenizer to ensure the same word-to-integer mapping
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("\nModel Evaluation Metrics (Final Epoch):")
print(f"Loss: {history.history['loss'][-1]:.4f}")
print(f"Accuracy: {history.history['accuracy'][-1]:.4f}")
print("Model and Tokenizer saved successfully! You can now run app.py.")
