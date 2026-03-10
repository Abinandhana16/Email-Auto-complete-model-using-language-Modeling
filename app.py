# app.py
from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# ==========================================
# FLASK BACKEND FOR WEB INTERFACE
# ==========================================

app = Flask(__name__)

# Global variables for model and tokenizer
model = None
tokenizer = None
MAX_SEQUENCE_LEN = 12  # Matches the training phase

def load_resources():
    """Loads the model and tokenizer into memory when the server starts."""
    global model, tokenizer
    print("Loading deep learning model and tokenizer...")
    try:
        model = tf.keras.models.load_model('email_model.keras')
        with open('tokenizer.pickle', 'rb') as handle:
            tokenizer = pickle.load(handle)
        print("Resources loaded successfully.")
    except Exception as e:
        print(f"Warning: Could not load model. Did you run train.py first? Error: {e}")

# Load them immediately
load_resources()

@app.route('/')
def home():
    """Renders the HTML Frontend."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint that receives text typed by user via JavaScript,
    and returns top 3 word predictions as JSON.
    """
    # 1. Get JSON data sent from the browser
    data = request.get_json()
    text = data.get('text', '')

    # Return empty list if user hasn't typed anything
    if not text.strip() or model is None:
        return jsonify({'predictions': []})

    # 2. Convert raw text to integer tokens
    token_list = tokenizer.texts_to_sequences([text.lower()])[0]
    
    # If words are unknown, we might end up with an empty sequence
    if not token_list:
        return jsonify({'predictions': []})

    # 3. Pad sequence to fit model input shape
    token_list = pad_sequences([token_list], maxlen=MAX_SEQUENCE_LEN-1, padding='pre')
    
    # 4. Predict probabilities using our Stacked Bidirectional RNN
    predicted_probs = model.predict(token_list, verbose=0)[0]
    
    # 5. Extract top 3 word indices
    top_3_indices = np.argsort(predicted_probs)[-3:][::-1]
    
    # 6. Map integers back to strings
    suggested_words = []
    for index in top_3_indices:
        for word, idx in tokenizer.word_index.items():
            if idx == index:
                suggested_words.append(word)
                break

    # Return predictions as JSON to the frontend
    return jsonify({'predictions': suggested_words})

if __name__ == '__main__':
    # Start the Flask development server on port 5000
    app.run(debug=True, port=5000)
