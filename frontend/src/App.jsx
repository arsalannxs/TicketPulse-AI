import React, { useState, useEffect } from "react";
import {
  Send,
  Sparkles,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Plus,
  MessageSquare,
  Activity,
  CornerDownRight,
} from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";

export default function App() {
  const [tickets, setTickets] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [repliesHistory, setRepliesHistory] = useState({});
  const [draftReply, setDraftReply] = useState("");

  // ML Telemetry State
  const [prediction, setPrediction] = useState({
    sentiment: "NEUTRAL",
    sentiment_confidence: 0,
    tone_token: "<TONE_NEUTRAL>",
    top_predictions: [],
    ghost_text: "",
    latency_ms: 0,
  });

  // Custom Ticket Modal State
  const [showNewTicket, setShowNewTicket] = useState(false);
  const [newCustomer, setNewCustomer] = useState("");
  const [newSubject, setNewSubject] = useState("");
  const [newMessage, setNewMessage] = useState("");

  useEffect(() => {
    fetch(`${API_BASE}/api/tickets`)
      .then((res) => res.json())
      .then((data) => {
        setTickets(data.tickets);
        if (data.tickets.length > 0) {
          setSelectedId(data.tickets[0].id);
        }
      })
      .catch((err) => console.error("Backend not connected:", err));
  }, []);

  const activeTicket = tickets.find((t) => t.id === selectedId);

  // Trigger Live LSTM + Sentiment Inference whenever ticket or draft changes
  useEffect(() => {
    if (!activeTicket) return;

    const controller = new AbortController();
    const timer = setTimeout(() => {
      fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          customer_message: activeTicket.message,
          current_reply: draftReply,
        }),
      })
        .then((res) => res.json())
        .then((data) => setPrediction(data))
        .catch(() => {});
    }, 50);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [activeTicket, draftReply]);

  const acceptGhostText = () => {
    if (!prediction.ghost_text) return;
    setDraftReply((prev) => prev + prediction.ghost_text + " ");
  };

  const insertWordChip = (word) => {
    setDraftReply((prev) => {
      const trimmed = prev.endsWith(" ") || prev === "" ? prev : prev.replace(/\S+$/, "");
      return trimmed + word + " ";
    });
  };

  const handleKeyDown = (e) => {
    if (e.key === "Tab" && prediction.ghost_text) {
      e.preventDefault();
      acceptGhostText();
    }
  };

  const handleSendReply = () => {
    if (!draftReply.trim() || !activeTicket) return;
    const formatted = draftReply.trim();
    const finalReply = formatted.endsWith(".") || formatted.endsWith("!") ? formatted : formatted + ".";

    setRepliesHistory((prev) => ({
      ...prev,
      [activeTicket.id]: [
        ...(prev[activeTicket.id] || []),
        { text: finalReply, time: "Just now" },
      ],
    }));
    setDraftReply("");
  };

  const handleCreateTicket = (e) => {
    e.preventDefault();
    if (!newMessage.trim()) return;
    const created = {
      id: `TCK-${Math.floor(1046 + Math.random() * 900)}`,
      customer: newCustomer.trim() || "Guest User",
      email: "customer@example.com",
      subject: newSubject.trim() || "Live Demo Support Inquiry",
      message: newMessage.trim(),
      time: "Just now",
    };
    setTickets([created, ...tickets]);
    setSelectedId(created.id);
    setDraftReply("");
    setNewCustomer("");
    setNewSubject("");
    setNewMessage("");
    setShowNewTicket(false);
  };

  const isAngry = prediction.sentiment === "ANGRY";

  return (
    <div className="flex h-screen overflow-hidden bg-slate-100 font-sans">
      {/* LEFT SIDEBAR: INCOMING TICKETS */}
      <aside className="w-80 bg-white border-r border-slate-200 flex flex-col">
        <div className="p-4 border-b border-slate-200 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-bold">
              TP
            </div>
            <div>
              <h1 className="font-bold text-slate-900 leading-tight">TicketPulse</h1>
              <p className="text-xs text-slate-500">AI Support Copilot</p>
            </div>
          </div>
          <button
            onClick={() => setShowNewTicket(true)}
            className="p-2 rounded-lg bg-indigo-50 text-indigo-600 hover:bg-indigo-100 transition"
            title="Simulate New Ticket"
          >
            <Plus className="w-4 h-4" />
          </button>
        </div>

        <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 text-xs font-semibold text-slate-500 uppercase tracking-wider">
          Open Queue ({tickets.length})
        </div>

        <div className="flex-1 overflow-y-auto divide-y divide-slate-100">
          {tickets.map((t) => {
            const active = t.id === selectedId;
            return (
              <button
                key={t.id}
                onClick={() => {
                  setSelectedId(t.id);
                  setDraftReply("");
                }}
                className={`w-full text-left p-4 transition ${
                  active ? "bg-indigo-50/70 border-l-4 border-indigo-600" : "hover:bg-slate-50"
                }`}
              >
                <div className="flex justify-between items-center mb-1">
                  <span className="text-xs font-mono font-semibold text-indigo-600">{t.id}</span>
                  <span className="text-xs text-slate-400">{t.time}</span>
                </div>
                <p className="font-semibold text-sm text-slate-900 truncate">{t.customer}</p>
                <p className="text-xs font-medium text-slate-700 truncate mt-0.5">{t.subject}</p>
                <p className="text-xs text-slate-500 line-clamp-2 mt-1">{t.message}</p>
              </button>
            );
          })}
        </div>
      </aside>

      {/* CENTER PANEL: CONVERSATION & GHOST-TEXT REPLY BOX */}
      <main className="flex-1 flex flex-col bg-slate-50">
        {activeTicket ? (
          <>
            {/* Top Ticket Header + Live Sentiment Badge */}
            <header className="bg-white border-b border-slate-200 px-6 py-4 flex items-center justify-between">
              <div>
                <div className="flex items-center gap-2.5">
                  <h2 className="text-lg font-bold text-slate-900">{activeTicket.subject}</h2>
                  <span className="text-xs font-mono bg-slate-100 text-slate-600 px-2 py-0.5 rounded">
                    {activeTicket.id}
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-0.5">
                  From <span className="font-medium text-slate-700">{activeTicket.customer}</span> ({activeTicket.email})
                </p>
              </div>

              {/* Live Sentiment Badge */}
              <div
                className={`flex items-center gap-2 px-3.5 py-1.5 rounded-full text-xs font-bold border ${
                  isAngry
                    ? "bg-rose-50 text-rose-700 border-rose-200"
                    : "bg-emerald-50 text-emerald-700 border-emerald-200"
                }`}
              >
                {isAngry ? (
                  <AlertTriangle className="w-4 h-4 text-rose-600" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                )}
                <span>MOOD: {prediction.sentiment}</span>
                <span className="opacity-75">({prediction.sentiment_confidence}%)</span>
              </div>
            </header>

            {/* Chat Thread */}
            <div className="flex-1 overflow-y-auto p-6 space-y-4">
              {/* Customer Bubble */}
              <div className="max-w-2xl bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-bold text-slate-800">{activeTicket.customer}</span>
                  <span className="text-xs text-slate-400">{activeTicket.time}</span>
                </div>
                <p className="text-sm text-slate-700 leading-relaxed">{activeTicket.message}</p>
              </div>

              {/* Agent Sent Replies */}
              {(repliesHistory[activeTicket.id] || []).map((rep, idx) => (
                <div
                  key={idx}
                  className="max-w-2xl ml-auto bg-indigo-600 text-white rounded-2xl p-4 shadow-sm"
                >
                  <div className="flex items-center justify-between mb-1.5 text-indigo-200 text-xs">
                    <span className="font-semibold">Support Agent (You)</span>
                    <span>{rep.time}</span>
                  </div>
                  <p className="text-sm leading-relaxed">{rep.text}</p>
                </div>
              ))}
            </div>

            {/* AI Autocomplete Reply Composer */}
            <div className="bg-white border-t border-slate-200 p-4">
              <div className="max-w-4xl mx-auto">
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-indigo-600">
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>LSTM Reply Copilot Active</span>
                  </div>
                  {prediction.ghost_text ? (
                    <button
                      onClick={acceptGhostText}
                      className="text-xs bg-slate-100 hover:bg-slate-200 text-slate-600 px-2 py-0.5 rounded border border-slate-300 font-mono transition"
                    >
                      Press Tab ⇥ to accept
                    </button>
                  ) : (
                    draftReply.trim().length > 0 && (
                      <span className="text-xs text-emerald-600 font-medium">
                        ✓ Complete sentence suggested
                      </span>
                    )
                  )}
                </div>

                {/* Ghost-Text Layered Input */}
                <div className="relative w-full h-28 rounded-xl border border-slate-300 focus-within:border-indigo-500 focus-within:ring-2 focus-within:ring-indigo-100 bg-white overflow-hidden">
                  {/* Background Mirror Layer showing typed text + grey ghost prediction */}
                  <div
                    aria-hidden="true"
                    className="absolute inset-0 p-3.5 text-sm leading-6 font-sans whitespace-pre-wrap break-words pointer-events-none select-none"
                  >
                    <span className="text-transparent">{draftReply}</span>
                    <span className="text-slate-400">{prediction.ghost_text}</span>
                  </div>

                  {/* Foreground Transparent Textarea */}
                  <textarea
                    value={draftReply}
                    onChange={(e) => setDraftReply(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder={
                      prediction.ghost_text
                        ? ""
                        : "Start typing your reply (or press Tab immediately for AI opener)..."
                    }
                    className="relative z-10 w-full h-full p-3.5 text-sm leading-6 font-sans bg-transparent text-slate-900 resize-none focus:outline-none"
                  />
                </div>

                {/* Quick Click Word Chips + Send Button */}
                <div className="flex items-center justify-between mt-3">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="text-xs text-slate-400 mr-1 flex items-center gap-1">
                      <CornerDownRight className="w-3 h-3" /> Next words:
                    </span>
                    {prediction.top_predictions.map((item, i) => (
                      <button
                        key={i}
                        onClick={() => insertWordChip(item.word)}
                        className="text-xs px-2.5 py-1 rounded-md bg-slate-100 hover:bg-indigo-50 hover:text-indigo-700 text-slate-700 border border-slate-200 transition font-medium"
                      >
                        {item.word}
                      </button>
                    ))}
                  </div>

                  <button
                    onClick={handleSendReply}
                    className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-semibold px-4 py-2 rounded-lg shadow-sm transition"
                  >
                    <Send className="w-4 h-4" />
                    Send Reply
                  </button>
                </div>
              </div>
            </div>
          </>
        ) : (
          <div className="flex-1 flex items-center justify-center text-slate-400">
            <MessageSquare className="w-6 h-6 mr-2" /> Select a ticket to start
          </div>
        )}
      </main>

      {/* RIGHT PANEL: LIVE ML TELEMETRY (EXAMINER FLEX) */}
      <aside className="w-80 bg-slate-900 text-slate-100 p-5 flex flex-col justify-between border-l border-slate-800">
        <div>
          <div className="flex items-center gap-2 pb-4 border-b border-slate-800">
            <Cpu className="w-5 h-5 text-indigo-400" />
            <div>
              <h3 className="text-sm font-bold text-white">Live ML Telemetry</h3>
              <p className="text-xs text-slate-400">Real-Time Inference Engine</p>
            </div>
          </div>

          {/* Model Metrics */}
          <div className="grid grid-cols-2 gap-3 my-4">
            <div className="bg-slate-800/80 p-3 rounded-xl border border-slate-700/60">
              <p className="text-[11px] text-slate-400 uppercase">Latency</p>
              <p className="text-lg font-mono font-bold text-emerald-400 mt-0.5 flex items-center gap-1">
                <Activity className="w-4 h-4" /> {prediction.latency_ms} ms
              </p>
            </div>
            <div className="bg-slate-800/80 p-3 rounded-xl border border-slate-700/60">
              <p className="text-[11px] text-slate-400 uppercase">Tone Prefix</p>
              <p className="text-xs font-mono font-bold text-amber-300 mt-1.5 truncate">
                {prediction.tone_token}
              </p>
            </div>
          </div>

          {/* Top-5 Softmax Probability Bars */}
          <div className="mt-6">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
              Top-5 Next-Word Probabilities
            </h4>
            <div className="space-y-3">
              {prediction.top_predictions.map((item, idx) => (
                <div key={idx} className="bg-slate-800/50 p-2.5 rounded-lg border border-slate-800">
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="font-mono font-semibold text-indigo-300">{item.word}</span>
                    <span className="font-mono text-slate-300">{item.probability}%</span>
                  </div>
                  <div className="w-full bg-slate-700 h-1.5 rounded-full overflow-hidden">
                    <div
                      className="bg-indigo-500 h-full rounded-full transition-all duration-150"
                      style={{ width: `${Math.min(100, item.probability)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="bg-slate-800/60 border border-slate-700/50 rounded-xl p-3 text-xs text-slate-400 leading-relaxed">
          <span className="text-slate-200 font-semibold block mb-1">Architecture:</span>
          TF-IDF Sentiment Classifier routes context into a 2-Layer PyTorch LSTM conditioned on customer emotion.
        </div>
      </aside>

      {/* MODAL: SIMULATE NEW TICKET FOR LIVE DEMO */}
      {showNewTicket && (
        <div className="fixed inset-0 bg-slate-900/50 flex items-center justify-center z-50 p-4">
          <form
            onSubmit={handleCreateTicket}
            className="bg-white rounded-2xl max-w-md w-full p-6 shadow-xl space-y-4"
          >
            <h3 className="text-lg font-bold text-slate-900">Simulate Incoming Ticket</h3>
            <p className="text-xs text-slate-500">
              Type an angry complaint or a normal question to see the ML sentiment router adapt in real time.
            </p>
            <input
              type="text"
              placeholder="Customer Name (e.g., Kabir Das)"
              value={newCustomer}
              onChange={(e) => setNewCustomer(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg"
            />
            <input
              type="text"
              placeholder="Ticket Subject"
              value={newSubject}
              onChange={(e) => setNewSubject(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg"
            />
            <textarea
              required
              rows={3}
              placeholder="Customer message (e.g., 'My app keeps crashing, I want a refund now!')"
              value={newMessage}
              onChange={(e) => setNewMessage(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg"
            />
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowNewTicket(false)}
                className="px-4 py-2 text-sm text-slate-600 hover:bg-slate-100 rounded-lg"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 text-sm font-semibold bg-indigo-600 text-white rounded-lg hover:bg-indigo-700"
              >
                Create Ticket
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}