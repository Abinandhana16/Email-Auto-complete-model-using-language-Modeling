# predict.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# ==========================================
# PREDICTION TEST SCRIPT
# This file is used to test the model in the terminal before starting the web interface
# ==========================================

print("Loading saved model and tokenizer...")
# 1. Load the pre-trained Bidirectional RNN model
model = tf.keras.models.load_model('email_model.keras')

# 2. Load the vocabulary mapping (tokenizer)
with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

# We use the same max sequence length used in training.
# In a robust production app, this value should be saved alongside the tokenizer.
MAX_SEQUENCE_LEN = 12

def predict_top_3_words(seed_text):
    """
    Takes user input, cleans it, and predicts the top 3 next possible words.
    """
    # 1. Convert text to integer ID sequence
    token_list = tokenizer.texts_to_sequences([seed_text.lower()])[0]
    
    # 2. Pad the sequence to match the input shape expected by the model
    token_list = pad_sequences([token_list], maxlen=MAX_SEQUENCE_LEN-1, padding='pre')
    
    # 3. Feed forward through the model to get probabilities for the next word
    predicted_probs = model.predict(token_list, verbose=0)[0]
    
    # 4. Extract the indices (IDs) of the top 3 highest probabilities
    # argsort sorts ascending, so we take the last 3 elements and reverse them
    top_3_indices = np.argsort(predicted_probs)[-3:][::-1]
    
    # 5. Convert numerical IDs back to human-readable words
    suggested_words = []
    for index in top_3_indices:
        for word, idx in tokenizer.word_index.items():
            if idx == index:
                suggested_words.append(word)
                break
                
    return suggested_words

if __name__ == "__main__":
    # Test our prediction function on a sample phrase
    test_phrase = "Dear Sir I am writing to"
    print(f"\nUser Input: '{test_phrase}'")
    predictions = predict_top_3_words(test_phrase)
    
    print("\nTop 3 Autocomplete Suggestions:")
    for i, word in enumerate(predictions):
        print(f"{i+1}. {word}")
