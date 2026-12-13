# TicketPulse AI — Tone-Conditioned Customer Support Reply Copilot

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-3.4-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)

**TicketPulse AI** is a real-time, full-stack Machine Learning helpdesk copilot designed to assist customer support agents in drafting fast, empathetic, and context-aware responses. 

Unlike standard next-word prediction models that rely solely on preceding text, TicketPulse first classifies the customer's emotional state (`ANGRY` vs. `NEUTRAL`) and conditions a **2-Layer PyTorch LSTM** using special control tokens (`<TONE_ANGRY>`, `<TONE_NEUTRAL>`, and `<EOS>`). The frontend delivers a **Zendesk/Intercom-inspired 3-pane workspace** with VS Code-style inline ghost-text autocomplete (`Tab` to accept) and a live ML telemetry dashboard.

---

## Key Features

* **Real-Time Sentiment Routing:** Automatically detects frustrated or angry customers using a TF-IDF + Logistic Regression classifier and switches the reply generation tone dynamically.
* **Tone-Conditioned Sequence Modeling:** Injects `<TONE_ANGRY>` or `<TONE_NEUTRAL>` prefix tokens at index `0` of the LSTM input sequence to steer predictions toward empathetic apologies or direct informational resolutions.
* **Inline Ghost-Text Autocomplete (`Tab` to Accept):** Multi-word lookahead suggestions rendered directly inside the reply composer via a dual-layer mirrored text architecture.
* **Clean Sentence Termination (`<EOS>`):** Trained with explicit End-of-Sentence tokens so lookahead suggestions stop naturally once a complete sentence is formed—preventing infinite repetition loops.
* **Live ML Telemetry Sidebar:** Displays real-time inference latency (`~10–15 ms`), active conditioning tone token, and Top-5 next-word softmax probability bars on every keystroke.
* **Interactive Ticket Simulator:** Built-in modal (`+` button) to simulate incoming customer complaints or inquiries live during demos.

---

## System Architecture

```mermaid
flowchart LR
    A[Incoming Customer Ticket] --> B[TF-IDF + Logistic Regression]
    B -->|Sentiment: ANGRY / NEUTRAL| C[Control Token Router]
    C -->|Injects TONE_ANGRY or TONE_NEUTRAL| D[2-Layer PyTorch LSTM]
    E[Agent Draft Text] --> D
    D -->|Softmax Probabilities + Lookahead| F[FastAPI Inference Server]
    F -->|JSON < 15ms| G[React Ghost-Text UI & Telemetry Panel]
```

### How It Works Under the Hood
1. **Stage 1 — Fast Sentiment Classification:** Customer messages are vectorized using bigrams (`ngram_range=(1, 2)`) and passed through Logistic Regression (`< 2 ms` inference) to determine customer mood and confidence score.
2. **Stage 2 — Conditioned Sequence Prediction:** The detected mood maps to `<TONE_ANGRY>` or `<TONE_NEUTRAL>`, prepended to the agent's tokenized reply draft, padded to `MAX_SEQ_LEN = 14`, and fed into a 2-layer LSTM (`embed_dim=64`, `hidden_dim=128`).
3. **Stage 3 — Greedy Lookahead & `<EOS>` Pruning:** The backend computes Top-5 candidate probabilities for UI chips/bars and runs a 3-step lookahead rollout that halts immediately if `<EOS>` is predicted.

---

## Project Structure

```text
ticketpulse-ai/
├── backend/
│   ├── data/
│   │   └── support_conversations.json   # Sentiment & tone-tagged agent reply dataset
│   ├── saved_models/                    # Generated automatically after running train.py
│   │   ├── lstm_next_word.pth           # Trained PyTorch LSTM weights
│   │   ├── sentiment_model.pkl          # Serialized TF-IDF + Logistic Regression pipeline
│   │   └── vocab.json                   # Word-to-index and index-to-word mappings
│   ├── main.py                          # FastAPI server & real-time inference endpoints
│   ├── requirements.txt                 # Python dependencies
│   └── train.py                         # Model training & vocabulary builder script
├── frontend/
│   ├── src/
│   │   ├── App.jsx                      # 3-pane Helpdesk UI, Ghost-Text editor & Telemetry
│   │   ├── index.css                    # Tailwind CSS directives
│   │   └── main.jsx                     # React entry point
│   ├── index.html
│   ├── package.json
│   ├── postcss.config.js
│   └── tailwind.config.js
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites
* **Python** 3.10 or higher
* **Node.js** 18+ and **npm**

### 1. Clone the Repository
```bash
git clone [https://github.com/arsalannxs/TicketPulse-AI.git](https://github.com/arsalannxs/TicketPulse-AI.git)
cd TicketPulse-AI
```

### 2. Backend Setup & Model Training
Open a terminal and run:

```bash
cd backend
python -m venv venv

# Activate virtual environment:
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Mac / Linux:
source venv/bin/activate

# Install dependencies and train both ML models:
pip install -r requirements.txt
python train.py

# Start the FastAPI server:
uvicorn main:app --reload --port 8000
```
*The API will be live at `http://127.0.0.1:8000` (Interactive Swagger docs available at `http://127.0.0.1:8000/docs`).*

### 3. Frontend Setup
Open a second terminal window and run:

```bash
cd frontend
npm install
npm run dev
```
*Open `http://localhost:5173` in your browser.*

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/tickets` | Fetches the initial queue of sample customer support tickets. |
| `POST` | `/api/predict` | Runs sentiment classification and LSTM next-word lookahead inference. |

**Sample `POST /api/predict` Payload:**
```json
{
  "customer_message": "My order has been delayed for five days and nobody is replying!",
  "current_reply": "I sincerely"
}
```

**Sample Response:**
```json
{
  "sentiment": "ANGRY",
  "sentiment_confidence": 84.6,
  "tone_token": "<TONE_ANGRY>",
  "top_predictions": [
    { "word": "apologize", "probability": 96.4 },
    { "word": "understand", "probability": 1.8 }
  ],
  "ghost_text": " apologize for the",
  "latency_ms": 11.42
}
```

---

## Future Improvements

* **Subword Tokenization (BPE):** Replace word-level vocabulary with Byte-Pair Encoding to eliminate `<UNK>` tokens on unseen words.
* **Domain Dataset Scaling:** Fine-tune on larger open-source customer support corpora (e.g., Bitext Customer Support Dataset) for broader multi-industry coverage.
* **Knowledge-Base RAG Integration:** Ground reply suggestions in live order-tracking APIs and company refund policies.

---

## Author

**Arsalan** — [GitHub (@arsalannxs)](https://github.com/arsalannxs)
