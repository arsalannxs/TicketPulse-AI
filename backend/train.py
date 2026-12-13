import json
import os
import re
import pickle
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

os.makedirs("saved_models", exist_ok=True)


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9'\s]", "", text)
    return re.sub(r"\s+", " ", text)


class NextWordLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        last_hidden = lstm_out[:, -1, :]
        logits = self.fc(last_hidden)
        return logits


def train_models():
    with open("data/support_conversations.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # 1. Train Sentiment Classifier
    print("Training Sentiment Classifier...")
    sent_texts = [clean_text(item["text"]) for item in dataset["sentiment_samples"]]
    sent_labels = [item["label"] for item in dataset["sentiment_samples"]]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1500)
    X_sent = vectorizer.fit_transform(sent_texts)

    clf = LogisticRegression(C=2.5)
    clf.fit(X_sent, sent_labels)

    with open("saved_models/sentiment_model.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "classifier": clf}, f)
    print("Saved sentiment_model.pkl")

    # 2. Build Vocabulary for Tone-Conditioned LSTM (Index 4 = <EOS>)
    print("Preparing sequences for Tone-Conditioned Next-Word LSTM...")
    special_tokens = ["<PAD>", "<UNK>", "<TONE_ANGRY>", "<TONE_NEUTRAL>", "<EOS>"]
    vocab = {tok: idx for idx, tok in enumerate(special_tokens)}

    tokenized_sequences = []
    for item in dataset["agent_replies"]:
        tone_token = "<TONE_ANGRY>" if item["tone"] == "ANGRY" else "<TONE_NEUTRAL>"
        words = clean_text(item["reply"]).split()
        for w in words:
            if w not in vocab:
                vocab[w] = len(vocab)
        tokenized_sequences.append([tone_token] + words + ["<EOS>"])

    idx_to_word = {idx: word for word, idx in vocab.items()}

    # Generate n-gram training pairs: [tone, w1, ..., wk] -> wk+1
    MAX_SEQ_LEN = 14
    X_data, y_data = [], []

    for seq in tokenized_sequences:
        token_ids = [vocab[w] for w in seq]
        for i in range(1, len(token_ids)):
            context = token_ids[max(0, i - MAX_SEQ_LEN):i]
            target = token_ids[i]
            padded_context = [0] * (MAX_SEQ_LEN - len(context)) + context
            X_data.append(padded_context)
            y_data.append(target)

    X_tensor = torch.tensor(X_data, dtype=torch.long)
    y_tensor = torch.tensor(y_data, dtype=torch.long)

    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=16, shuffle=True)

    # 3. Train LSTM Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NextWordLSTM(vocab_size=len(vocab), embed_dim=64, hidden_dim=128).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    model.train()
    for epoch in range(160):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 40 == 0:
            print(f"Epoch [{epoch+1}/160] - Loss: {total_loss / len(loader):.4f}")

    torch.save({
        "model_state": model.state_dict(),
        "vocab_size": len(vocab),
        "max_seq_len": MAX_SEQ_LEN
    }, "saved_models/lstm_next_word.pth")

    with open("saved_models/vocab.json", "w", encoding="utf-8") as f:
        json.dump({"word_to_idx": vocab, "idx_to_word": idx_to_word}, f, indent=2)

    print("Saved lstm_next_word.pth and vocab.json successfully!")


if __name__ == "__main__":
    train_models()