import json
import re
import time
import pickle
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="TicketPulse AI Copilot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EOS_IDX = 4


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
        return self.fc(lstm_out[:, -1, :])


# Load trained artifacts at startup
with open("saved_models/sentiment_model.pkl", "rb") as f:
    sent_bundle = pickle.load(f)
    vectorizer = sent_bundle["vectorizer"]
    sentiment_clf = sent_bundle["classifier"]

with open("saved_models/vocab.json", "r", encoding="utf-8") as f:
    vocab_data = json.load(f)
    word_to_idx = vocab_data["word_to_idx"]
    idx_to_word = {int(k): v for k, v in vocab_data["idx_to_word"].items()}

checkpoint = torch.load("saved_models/lstm_next_word.pth", map_location="cpu", weights_only=True)
MAX_SEQ_LEN = checkpoint["max_seq_len"]
lstm_model = NextWordLSTM(vocab_size=checkpoint["vocab_size"])
lstm_model.load_state_dict(checkpoint["model_state"])
lstm_model.eval()

SAMPLE_TICKETS = [
    {
        "id": "TCK-1042",
        "customer": "Rohan Sharma",
        "email": "rohan.s@example.com",
        "subject": "Order delayed by 5 days & no response!",
        "message": "My order has been delayed for five days and nobody is replying! This is ridiculous, fix this now.",
        "time": "2m ago"
    },
    {
        "id": "TCK-1043",
        "customer": "Ananya Verma",
        "email": "ananya.v@example.com",
        "subject": "How to update billing address?",
        "message": "Hi, how do I update my billing address in the profile settings? Also share last month's invoice.",
        "time": "8m ago"
    },
    {
        "id": "TCK-1044",
        "customer": "Vikram Mehta",
        "email": "vikram.m@example.com",
        "subject": "Charged twice on credit card!",
        "message": "I was charged twice on my credit card. Worst customer service ever, I want a full refund immediately.",
        "time": "14m ago"
    },
    {
        "id": "TCK-1045",
        "customer": "Priya Nair",
        "email": "priya.n@example.com",
        "subject": "Upgrading plan to Pro tier",
        "message": "Hello, I want to upgrade my current plan to the pro tier. Please let me know what payment methods you accept.",
        "time": "21m ago"
    }
]


class PredictRequest(BaseModel):
    customer_message: str
    current_reply: str


def get_next_word_probs(token_ids: list[int]):
    context = token_ids[-MAX_SEQ_LEN:]
    padded = [0] * (MAX_SEQ_LEN - len(context)) + context
    x = torch.tensor([padded], dtype=torch.long)
    with torch.no_grad():
        logits = lstm_model(x)[0]
        # Mask out <PAD>, <UNK>, <TONE_ANGRY>, <TONE_NEUTRAL> (keep <EOS>=4 unmasked)
        logits[0:4] = -1e9
        probs = torch.softmax(logits, dim=-1)
    return probs


@app.get("/api/tickets")
def get_tickets():
    return {"tickets": SAMPLE_TICKETS}


@app.post("/api/predict")
def predict_copilot(req: PredictRequest):
    start_time = time.perf_counter()

    # 1. Predict Customer Sentiment
    cleaned_cust = clean_text(req.customer_message)
    X_vec = vectorizer.transform([cleaned_cust])
    sentiment = sentiment_clf.predict(X_vec)[0]
    sent_probs = sentiment_clf.predict_proba(X_vec)[0]
    sent_confidence = round(float(max(sent_probs)) * 100, 1)

    tone_token = "<TONE_ANGRY>" if sentiment == "ANGRY" else "<TONE_NEUTRAL>"
    tone_id = word_to_idx[tone_token]

    # 2. Tokenize agent's current reply
    raw_reply = req.current_reply
    ends_with_space = raw_reply.endswith(" ") or len(raw_reply) == 0
    cleaned_reply = clean_text(raw_reply)
    words = cleaned_reply.split() if cleaned_reply else []

    partial_prefix = ""
    if not ends_with_space and words:
        partial_prefix = words[-1]
        context_words = words[:-1]
    else:
        context_words = words

    token_ids = [tone_id] + [word_to_idx.get(w, 1) for w in context_words]
    probs = get_next_word_probs(token_ids)

    # Filter real vocabulary words (index >= 5) for UI probability bars & chips
    candidates = []
    for idx in range(5, len(idx_to_word)):
        word = idx_to_word[idx]
        if partial_prefix and not word.startswith(partial_prefix):
            continue
        candidates.append((word, float(probs[idx]) * 100))

    candidates.sort(key=lambda x: x[1], reverse=True)
    top_5 = [{"word": w, "probability": round(p, 1)} for w, p in candidates[:5]]

    # 3. Generate lookahead ghost text (stop automatically if <EOS> is reached)
    ghost_words = []
    sim_ids = list(token_ids)
    top_token_idx = int(torch.argmax(probs).item())

    sentence_finished = (not partial_prefix) and (len(context_words) > 0) and (top_token_idx == EOS_IDX)

    if top_5 and not sentence_finished:
        first_word = top_5[0]["word"]
        if partial_prefix:
            ghost_words.append(first_word[len(partial_prefix):])
        else:
            prefix_space = "" if (len(raw_reply) == 0 or raw_reply.endswith(" ")) else " "
            ghost_words.append(prefix_space + first_word)

        sim_ids.append(word_to_idx.get(first_word, 1))

        # Predict up to 2 more words ahead unless <EOS> is hit
        for _ in range(2):
            next_probs = get_next_word_probs(sim_ids)
            next_idx = int(torch.argmax(next_probs).item())
            if next_idx == EOS_IDX:
                break
            next_word = idx_to_word[next_idx]
            ghost_words.append(" " + next_word)
            sim_ids.append(next_idx)

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "sentiment": sentiment,
        "sentiment_confidence": sent_confidence,
        "tone_token": tone_token,
        "top_predictions": top_5,
        "ghost_text": "".join(ghost_words),
        "latency_ms": latency_ms
    }