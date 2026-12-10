const STORAGE_KEY = "sentiment_analyzer_history_v1";

const SENTIMENT_THEME = {
    Positive: { className: "is-positive", displayLabel: "Positive" },
    Neutral: { className: "is-neutral", displayLabel: "Neutral / Moderate" },
    Negative: { className: "is-negative", displayLabel: "Negative" },
};

const form = document.getElementById("sentiment-form");
const commentInput = document.getElementById("comment-input");
const charCount = document.getElementById("char-count");
const analyzeBtn = document.getElementById("analyze-btn");
const clearBtn = document.getElementById("clear-btn");
const btnSpinner = document.getElementById("btn-spinner");
const btnLabel = document.getElementById("btn-label");
const errorBanner = document.getElementById("error-banner");
const loadingState = document.getElementById("loading-state");

const resultCard = document.getElementById("result-card");
const sentimentBadge = document.getElementById("sentiment-badge");
const labelIdTag = document.getElementById("label-id-tag");
const confidenceValue = document.getElementById("confidence-value");
const confidenceProgressbar = document.getElementById("confidence-progressbar");
const confidenceFill = document.getElementById("confidence-fill");
const probabilitiesBreakdown = document.getElementById("probabilities-breakdown");

const totalCountEl = document.getElementById("total-count");
const statPositiveEl = document.getElementById("stat-positive");
const statNeutralEl = document.getElementById("stat-neutral");
const statNegativeEl = document.getElementById("stat-negative");
const pctPositiveEl = document.getElementById("pct-positive");
const pctNeutralEl = document.getElementById("pct-neutral");
const pctNegativeEl = document.getElementById("pct-negative");
const distPositiveEl = document.getElementById("dist-positive");
const distNeutralEl = document.getElementById("dist-neutral");
const distNegativeEl = document.getElementById("dist-negative");

const historyEmptyEl = document.getElementById("history-empty");
const historyListEl = document.getElementById("history-list");
const clearHistoryBtn = document.getElementById("clear-history-btn");

let analysisHistory = loadHistory();

function loadHistory() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed : [];
    } catch {
        return [];
    }
}

function saveHistory() {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(analysisHistory));
    } catch {
        // Ignore storage quota errors cleanly.
    }
}

function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("hidden");
}

function hideError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
}

function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading;
    clearBtn.disabled = isLoading;
    btnSpinner.classList.toggle("hidden", !isLoading);
    btnLabel.textContent = isLoading ? "Analyzing..." : "Analyze";
    loadingState.classList.toggle("hidden", !isLoading);
}

function renderResult(data) {
    const theme = SENTIMENT_THEME[data.sentiment] || SENTIMENT_THEME.Neutral;

    resultCard.classList.remove("hidden", "is-positive", "is-neutral", "is-negative");
    resultCard.classList.add(theme.className);

    sentimentBadge.textContent = theme.displayLabel;
    labelIdTag.textContent = `Label ${data.label_id}`;
    confidenceValue.textContent = `${data.confidence.toFixed(2)}%`;

    confidenceProgressbar.setAttribute("aria-valuenow", String(data.confidence));
    confidenceFill.style.width = `${Math.min(100, Math.max(0, data.confidence))}%`;

    probabilitiesBreakdown.innerHTML = "";
    const order = ["Positive", "Neutral", "Negative"];
    const barClassMap = {
        Positive: "prob-bar-positive",
        Neutral: "prob-bar-neutral",
        Negative: "prob-bar-negative",
    };

    if (data.probabilities) {
        order.forEach((key) => {
            const pct = Number(data.probabilities[key] ?? 0);
            const row = document.createElement("div");
            row.className = "prob-row";

            const labelSpan = document.createElement("span");
            labelSpan.className = "prob-label";
            labelSpan.textContent = SENTIMENT_THEME[key].displayLabel;

            const track = document.createElement("div");
            track.className = "prob-bar-track";

            const fill = document.createElement("div");
            fill.className = `prob-bar-fill ${barClassMap[key]}`;
            fill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
            track.appendChild(fill);

            const pctSpan = document.createElement("span");
            pctSpan.className = "prob-pct";
            pctSpan.textContent = `${pct.toFixed(1)}%`;

            row.append(labelSpan, track, pctSpan);
            probabilitiesBreakdown.appendChild(row);
        });
    }
}

function renderStatsAndHistory() {
    const counts = { Positive: 0, Neutral: 0, Negative: 0 };
    analysisHistory.forEach((item) => {
        if (Object.prototype.hasOwnProperty.call(counts, item.sentiment)) {
            counts[item.sentiment] += 1;
        }
    });

    const total = analysisHistory.length;
    totalCountEl.textContent = `${total} analyzed`;
    statPositiveEl.textContent = String(counts.Positive);
    statNeutralEl.textContent = String(counts.Neutral);
    statNegativeEl.textContent = String(counts.Negative);

    const pctPos = total > 0 ? (counts.Positive / total) * 100 : 0;
    const pctNeu = total > 0 ? (counts.Neutral / total) * 100 : 0;
    const pctNeg = total > 0 ? (counts.Negative / total) * 100 : 0;

    pctPositiveEl.textContent = `${pctPos.toFixed(0)}%`;
    pctNeutralEl.textContent = `${pctNeu.toFixed(0)}%`;
    pctNegativeEl.textContent = `${pctNeg.toFixed(0)}%`;

    distPositiveEl.style.width = `${pctPos}%`;
    distNeutralEl.style.width = `${pctNeu}%`;
    distNegativeEl.style.width = `${pctNeg}%`;

    historyListEl.innerHTML = "";
    const hasHistory = total > 0;
    historyEmptyEl.classList.toggle("hidden", hasHistory);
    clearHistoryBtn.classList.toggle("hidden", !hasHistory);

    analysisHistory.forEach((entry) => {
        const theme = SENTIMENT_THEME[entry.sentiment] || SENTIMENT_THEME.Neutral;
        const li = document.createElement("li");
        li.className = "history-item";

        const top = document.createElement("div");
        top.className = "history-item-top";

        const pill = document.createElement("span");
        pill.className = `history-pill ${theme.className}`;
        pill.textContent = theme.displayLabel;

        const meta = document.createElement("span");
        meta.className = "history-meta";
        meta.textContent = `${entry.confidence.toFixed(2)}% • ${entry.timestamp}`;

        const text = document.createElement("p");
        text.className = "history-text";
        text.textContent = entry.comment;

        top.append(pill, meta);
        li.append(top, text);
        historyListEl.appendChild(li);
    });
}

async function handleAnalyzeSubmit(event) {
    event.preventDefault();
    hideError();

    const comment = commentInput.value;
    if (!comment.trim()) {
        showError("Please enter a comment before clicking Analyze.");
        commentInput.focus();
        return;
    }

    setLoading(true);
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ comment }),
        });

        const data = await response.json();
        if (!response.ok) {
            showError(data.error || "Unable to analyze the comment. Please try again.");
            return;
        }

        renderResult(data);

        const now = new Date();
        const timestamp = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        analysisHistory.unshift({
            comment: comment.trim(),
            label_id: data.label_id,
            sentiment: data.sentiment,
            confidence: data.confidence,
            timestamp,
        });
        saveHistory();
        renderStatsAndHistory();
    } catch {
        showError("Network error: could not reach the Sentiment Analyzer server.");
    } finally {
        setLoading(false);
    }
}

function handleClear() {
    commentInput.value = "";
    charCount.textContent = "0 characters";
    hideError();
    resultCard.classList.add("hidden");
    commentInput.focus();
}

commentInput.addEventListener("input", () => {
    const length = commentInput.value.length;
    charCount.textContent = `${length} ${length === 1 ? "character" : "characters"}`;
    if (errorBanner && !errorBanner.classList.contains("hidden") && commentInput.value.trim()) {
        hideError();
    }
});

form.addEventListener("submit", handleAnalyzeSubmit);
clearBtn.addEventListener("click", handleClear);
clearHistoryBtn.addEventListener("click", () => {
    analysisHistory = [];
    saveHistory();
    renderStatsAndHistory();
});

renderStatsAndHistory();
