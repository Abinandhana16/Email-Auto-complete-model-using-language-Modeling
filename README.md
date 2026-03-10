# Intelligent Email Auto-Complete System 
*Using Language Modeling with Stacked Bidirectional RNNs*

This is a complete end-to-end Deep Learning mini-project designed for a college lab demonstration. It demonstrates how to utilize Natural Language Processing (NLP) and Recurrent Neural Networks (RNNs) to predict the next word as a user types an email.

---

## 📁 Project Folder Structure

```
Email-Autocomplete-Project/
│
├── train.py                     # Script for Data Preprocessing and Model Training
├── predict.py                   # Script for testing model predictions directly in terminal
├── app.py                       # Python Flask server (Backend API)
├── email_model.keras            # Generated after training: The saved neural network
├── tokenizer.pickle             # Generated after training: Word-to-integer mapping
│
├── templates/
│   └── index.html               # The Frontend Web UI Structure
│
├── static/
│   ├── style.css                # Visual presentation (Colors, Flexbox, UI)
│   └── script.js                # Frontend API logic holding the debounce event listener
│
└── README.md                    # This documentation file
```

---

## 🧠 Project Architecture: Stacked Bidirectional RNNs Explained

This project focuses on **Language Modeling**, which involves mathematically calculating the probability of a word given prior context.

### 1. Why Bidirectional RNNs?
Standard RNNs or LSTMs interpret word sequences strictly in a forward direction (left-to-right). Memory diminishes over time.
**Bidirectional LSTMs** employ two parallel RNNs:
*   One processes the input text forward natively.
*   The other processes it backward simultaneously.
Their output vectors are then concatenated. By passing the user's typed input through a Bi-directional layer, the network establishes a deep, robust contextual representation, leading to more intelligent predictions than a simple forward pass.

### 2. What makes it a "Stacked" Architecture?
"Stacked" simply means placing multiple Recurrent hidden layers consecutively, one after the other.
*   **Layer 1 (Bi-LSTM):** Learns granular, lower-level sequential features (grammar, syntax basics). It returns a full sequence of hidden states (`return_sequences=True`).
*   **Layer 2 (Bi-LSTM):** Reads the output states from Layer 1 to discern high-level logical patterns before flattening the representation into a single contextual vector.

### 3. End-to-End Pipeline
`Raw Text` -> `Tokenizer` -> `Padding` -> `Embedding Layer` -> `BiLSTM #1` -> `BiLSTM #2` -> `Dense(Softmax)` -> `Top 3 Word Output`

---

## 🚀 Step-by-Step Instructions to Run the Project in VS Code

### Step 1: Environment Setup
1. Open this `Email-Autocomplete-Project` folder inside VS Code.
2. Open a new unified terminal in VS Code (`Terminal` -> `New Terminal`).
3. Ensure you have the required libraries installed:
```bash
pip install tensorflow numpy flask
```

### Step 2: Model Training & Evaluation 📈
Instead of relying on a pre-trained model, we will train one from scratch. Run the Python training script:
```bash
python train.py
```
* **What this does:**
  * Runs the Data Preprocessing logic (Text cleaning, tokenization, pad sequences).
  * Computes model evaluation metrics (`Categorical Crossentropy Loss` and `Accuracy`).
  * Saves `email_model.keras` and `tokenizer.pickle` to the hard drive.
* **Evaluation Metrics Context:** You will notice Accuracy approaching 1.0 (100%) and Loss reducing close to 0 as epochs pass.

### Step 3: Start the Backend Web Server
Run the Flask application to host the inference endpoint:
```bash
python app.py
```

### Step 4: Interact via Web Interface
1. Once the flask server is running, open a web browser.
2. Navigate to: `http://127.0.0.1:5000`
3. Try typing lines that exist in the trained corpus (e.g., `"Could you please provide an"` or `"I look forward to hearing"`).
4. Select a predicted word and notice how it integrates live!

---

## 📥 Dataset Information & Download Instructions
For out-of-the-box functionality, `train.py` defaults to a hard-coded mini corpus of business emails. 

### Expanding to the Enron Email Dataset
For a full-scale final project, you can integrate the massive **Enron Dataset** (500,000+ real emails).
1. Visit the Kaggle Enron repository: [Enron Email Dataset](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset)
2. Create a free Kaggle account and click "Download (1.7 GB)".
3. Extract `emails.csv`.
4. **How to integrate:** In `train.py`, use the Pandas library to load the dataset:
```python
import pandas as pd
df = pd.read_csv('emails.csv')
text_data = " ".join(df['message'].head(5000).tolist()) # Start with just 5,000 emails!
```
*(Warning: Training on the full 500,000 dataset will freeze an average laptop and requires cloud GPU resources).*
