# 🎬 IMDb Movie Review Sentiment Classification

A deep learning project that classifies IMDb movie reviews as **positive** or **negative** using a Bidirectional LSTM neural network built with TensorFlow/Keras.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Hyperparameters](#hyperparameters)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)

---

## 🔍 Overview

This project builds a **binary sentiment classifier** on the classic [IMDb dataset](https://keras.io/api/datasets/imdb/) (50,000 movie reviews — 25k train / 25k test). It uses a **Bidirectional LSTM** with global max-pooling to capture contextual information from both directions of a review and output a sentiment score between 0 (negative) and 1 (positive).

---

## 🧠 Model Architecture

```
Embedding(vocab_size=30000, output_dim=64, input_length=300)
    ↓
Bidirectional LSTM(units=64, return_sequences=True)
    ↓
Dropout(0.3)
    ↓
GlobalMaxPooling1D()
    ↓
Dense(64, activation='relu')
    ↓
Dropout(0.3)
    ↓
Dense(1, activation='sigmoid')   ← Output: probability of POSITIVE review
```

| Component            | Details                          |
|----------------------|----------------------------------|
| Loss function        | Binary Cross-Entropy             |
| Optimizer            | Adam                             |
| Metric               | Accuracy                         |
| Validation split     | 20% of training data             |

---

## 📊 Dataset

- **Source**: Built-in Keras IMDb dataset (`tensorflow.keras.datasets.imdb`)
- **Size**: 50,000 labelled reviews
  - Training set: 25,000 reviews
  - Test set: 25,000 reviews
- **Labels**: `0` = Negative, `1` = Positive
- **Vocabulary size**: Top 30,000 most frequent words
- **Sequence padding**: `post` padding / truncation to a fixed length of 300 tokens

---

## ⚙️ Hyperparameters

| Parameter       | Value  |
|-----------------|--------|
| `vocab_size`    | 30,000 |
| `max_len`       | 300    |
| `embedding_dim` | 64     |
| `lstm_units`    | 64     |
| `batch_size`    | 128    |
| `epochs`        | 10     |

---

## 📁 Project Structure

```
imdb-project/
├── imdb.py           # Main script: data loading, model training & inference
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation
```

---

## 🛠️ Installation

> **Python 3.8+** is recommended.

1. **Clone the repository**

```bash
git clone https://github.com/bk-oss/movie-review-classification.git
cd movie-review-classification
```

2. **Create a virtual environment (optional but recommended)**

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

Run the training script directly:

```bash
python imdb.py
```

The script will:
1. Load and explore the IMDb dataset
2. Pad sequences to a fixed length
3. Build and summarise the Bidirectional LSTM model
4. Train for 10 epochs with a 20% validation split
5. Evaluate on the test set and print accuracy
6. Run inference on three sample reviews

### Sample Inference

```python
predict_review("This movie was absolutely amazing, I loved every second of it!")
# Score: 0.9321  →  POSITIVE 😊

predict_review("my friend this movie sucked I don't know what it was about I hate it so much")
# Score: 0.0812  →  NEGATIVE 😞
```

---

## 📈 Results

| Metric        | Value (approx.) |
|---------------|-----------------|
| Test Accuracy | ~87–90%         |
| Test Loss     | ~0.28–0.35      |

> Exact values may vary slightly depending on hardware and random seeds.

---

## 📦 Dependencies

See [`requirements.txt`](requirements.txt) for the full list.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
