const API_BASE = window.API_BASE_URL || "http://127.0.0.1:8000";

const form = document.getElementById("predict-form");
const inputEl = document.getElementById("message-input");
const submitBtn = document.getElementById("submit-btn");
const clearBtn = document.getElementById("clear-btn");

const emptyBox = document.getElementById("empty-state");
const loadingBox = document.getElementById("loading-state");
const errorBox = document.getElementById("error-state");
const resultBox = document.getElementById("result-state");

const errorTitle = document.getElementById("error-title");
const errorDetail = document.getElementById("error-detail");
const verdictBadge = document.getElementById("verdict-badge");
const modelUsedText = document.getElementById("model-used-text");
const spamProbVal = document.getElementById("spam-prob-val");
const confidenceVal = document.getElementById("confidence-val");
const isSpamVal = document.getElementById("is-spam-val");

let isSubmitting = false;

function showOnly(targetBox) {
  [emptyBox, loadingBox, errorBox, resultBox].forEach((box) => {
    box.classList.toggle("visible", box === targetBox);
  });
}

function showError(title, message) {
  errorTitle.textContent = title;
  errorDetail.textContent = message;
  showOnly(errorBox);
}

document.querySelectorAll(".chip[data-sample]").forEach((chip) => {
  chip.addEventListener("click", () => {
    inputEl.value = chip.getAttribute("data-sample") || "";
    inputEl.focus();
  });
});

clearBtn.addEventListener("click", () => {
  inputEl.value = "";
  resultBox.classList.remove("result-spam", "result-ham");
  showOnly(emptyBox);
  inputEl.focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (isSubmitting) return;

  if (!inputEl.value.trim()) {
    showError("Blank message", "Please enter or select a non-empty message before classifying.");
    inputEl.focus();
    return;
  }

  isSubmitting = true;
  submitBtn.disabled = true;
  showOnly(loadingBox);

  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: inputEl.value }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      showError(`Request failed (${response.status})`, data.detail || "Unable to classify message.");
      return;
    }

    const isSpam = Boolean(data.is_spam);
    resultBox.classList.remove("result-spam", "result-ham");
    resultBox.classList.add(isSpam ? "result-spam" : "result-ham");

    verdictBadge.textContent = (data.prediction || (isSpam ? "spam" : "ham")).toUpperCase();
    modelUsedText.textContent = `Model: ${data.model_used || "default"}`;
    spamProbVal.textContent = `${(Number(data.spam_probability ?? 0) * 100).toFixed(2)}%`;
    confidenceVal.textContent = `${(Number(data.confidence_score ?? 0) * 100).toFixed(2)}%`;
    isSpamVal.textContent = isSpam ? "Yes" : "No";
    showOnly(resultBox);
  } catch {
    showError("Connection error", "Could not reach the classification API.");
  } finally {
    isSubmitting = false;
    submitBtn.disabled = false;
  }
});
