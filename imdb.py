# ==============================================================================
# IMDb Movie Review Sentiment Classification
# ==============================================================================
# This script implements a deep learning model using a Bidirectional LSTM
# to classify movie reviews from the IMDb dataset as positive or negative.
# ==============================================================================

# Step 0: Initial setup and defining the project scope
# The importation part
import matplotlib.pyplot as plt
import pandas as pd 
import numpy as np 
import os

# TensorFlow / Keras components for deep learning
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, GlobalMaxPooling1D, Bidirectional
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# Step 1: Define Model Hyperparameters
# ==========================================
# Hyperparameters control the model structure and training process.
vocab_size = 30000    # Consider only the top 30k most frequent words
max_len = 300         # Pad or truncate every review to 300 words
embedding_dim = 64    # Dimension of the word vector space
lstm_units = 64       # Number of hidden units in the LSTM layer
batch_size = 128      # Number of samples per gradient update
epochs = 10           # Number of times to iterate over the entire dataset

def load_data():
    """Load the IMDb dataset and display initial statistics."""
    print("Loading data...")
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=vocab_size)
    
    print(f"Dataset Loaded Successfully:")
    print(f"Training set: {len(x_train)} samples")
    print(f"Test set:     {len(x_test)} samples")
    print(f"Positive reviews in training set: {np.mean(y_train)*100:.1f}%\n")
    
    return (x_train, y_train), (x_test, y_test)

def prepare_data(x_train, x_test):
    """Pad sequences to ensure uniform input length for the neural network."""
    # We use 'post' padding to add zeros at the end of shorter reviews.
    x_train_padded = pad_sequences(x_train, maxlen=max_len, padding="post", truncating="post")
    x_test_padded  = pad_sequences(x_test,  maxlen=max_len, padding="post", truncating="post")
    
    print(f"Data shape after padding: {x_train_padded.shape}")
    return x_train_padded, x_test_padded

def build_model():
    """Construct the Bidirectional LSTM model architecture."""
    model = Sequential([
        # Embedding layer learns vector representations of words
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len),
        
        # Bidirectional LSTM captures context from both the past and future words
        Bidirectional(LSTM(lstm_units, return_sequences=True)),
        Dropout(0.3),
        
        # Global pooling reduces the sequence dimension to a single vector
        GlobalMaxPooling1D(),
        
        # Fully connected layers for classification
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),  # Sigmoid output for [0, 1] probability
    ])
    
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model

def plot_history(history):
    """Plot the training and validation accuracy/loss curves."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plt.show()

def main():
    # 1. Load Data
    (x_train, y_train), (x_test, y_test) = load_data()
    
    # 2. Preprocess Data
    x_train_padded, x_test_padded = prepare_data(x_train, x_test)
    
    # 3. Build and Summarize Model
    model = build_model()
    model.summary()
    
    # 4. Train Model
    print("\nStarting model training...")
    history = model.fit(
        x_train_padded, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2
    )
    
    # 5. Evaluate Model
    print("\nEvaluating on test set...")
    loss, accuracy = model.evaluate(x_test_padded, y_test, batch_size=batch_size)
    print(f"\nTest Loss     : {loss:.4f}")
    print(f"Test Accuracy : {accuracy * 100:.2f}%\n")
    
    # 6. Save Model (Recommended for persistence)
    # model.save("imdb_sentiment_model.h5")
    
    # 7. Real-world Demo Predictions
    print("Testing custom reviews:")
    word_index = imdb.get_word_index()
    
    def predict_custom(text):
        # Keras IMDb indices are offset by 3 (0=padding, 1=start, 2=OOV)
        tokens = [word_index.get(w.lower(), 2) + 3 for w in text.split()]
        tokens = [min(t, vocab_size - 1) for t in tokens]
        padded = pad_sequences([tokens], maxlen=max_len, padding="post")
        
        score  = model.predict(padded, verbose=0)[0][0]
        label  = "POSITIVE 😊" if score > 0.7 else ("NEGATIVE 😞" if score < 0.3 else "NEUTRAL/UNCERTAIN 🤔")
        
        print("-" * 60)
        print(f"Review: {text}")
        print(f"Score : {score:.4f}  →  {label}")

    predict_custom("my friend this movie sucked i dont know what it was about i hate it so much")
    predict_custom("This movie was absolutely amazing, I loved every second of it!") 
    predict_custom("i dont know how to feel about it, it kind of was weird and made me excited but also mad at the same time but mostly i hated it")

if __name__ == "__main__":
    main()