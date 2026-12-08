<<<<<<< HEAD
﻿function resolveApiBase() {
  if (typeof window.API_BASE_URL === "string" && window.API_BASE_URL.trim()) {
    return window.API_BASE_URL.trim().replace(/\/+$/, "");
  }
  const host = window.location.hostname;
  const port = window.location.port;
  if ((host === "127.0.0.1" || host === "localhost") && port !== "8085" && port !== "8000") {
    return "http://127.0.0.1:8085";
  }
  return "";
}

const API_BASE = resolveApiBase();
=======
const API_BASE = window.API_BASE_URL || "http://127.0.0.1:8085";
>>>>>>> d8e841c (chore: clean up temporary logs and finalize spam classifier changes)

const form = document.getElementById("predict-form");
const inputEl = document.getElementById("message-input");
const modelEl = document.getElementById("model-select");
const submitBtn = document.getElementById("submit-btn");
const clearBtn = document.getElementById("clear-btn");
const charCountEl = document.getElementById("char-count");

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

function updateCharCount() {
  if (charCountEl && inputEl) {
    charCountEl.textContent = `${inputEl.value.length} characters`;
  }
}

function showOnly(targetBox) {
  [emptyBox, loadingBox, errorBox, resultBox].forEach((box) => {
    if (box) box.classList.toggle("visible", box === targetBox);
  });
}

function showError(title, message) {
  errorTitle.textContent = title;
  errorDetail.textContent = message;
  showOnly(errorBox);
}

function animateResultReveal() {
  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
<<<<<<< HEAD
  if (prefersReduced || !window.gsap) return;
  window.gsap.fromTo(
    resultBox,
    { opacity: 0, y: 8 },
    { opacity: 1, y: 0, duration: 0.28, ease: "power2.out" }
=======
  if (prefersReduced || !window.gsap || !resultBox) return;
  window.gsap.fromTo(
    resultBox,
    { opacity: 0, y: 8 },
    { opacity: 1, y: 0, duration: 0.25, ease: "power2.out" }
>>>>>>> d8e841c (chore: clean up temporary logs and finalize spam classifier changes)
  );
}

document.querySelectorAll(".chip[data-sample]").forEach((chip) => {
  chip.addEventListener("click", () => {
    inputEl.value = chip.getAttribute("data-sample") || "";
<<<<<<< HEAD
    const el = document.getElementById("char-count");
    if (el) el.textContent = `${inputEl.value.length} characters`;
=======
    updateCharCount();
>>>>>>> d8e841c (chore: clean up temporary logs and finalize spam classifier changes)
    inputEl.focus();
  });
});

<<<<<<< HEAD
clearBtn.addEventListener("click", () => {
  inputEl.value = "";
  const el = document.getElementById("char-count");
  if (el) el.textContent = "0 characters";
  resultBox.classList.remove("result-spam", "result-ham");
  showOnly(emptyBox);
  inputEl.focus();
});
=======
if (clearBtn) {
  clearBtn.addEventListener("click", () => {
    inputEl.value = "";
    updateCharCount();
    resultBox.classList.remove("result-spam", "result-ham");
    showOnly(emptyBox);
    inputEl.focus();
  });
}

if (inputEl) {
  inputEl.addEventListener("input", updateCharCount);
}
>>>>>>> d8e841c (chore: clean up temporary logs and finalize spam classifier changes)

inputEl.addEventListener("input", () => {
  const el = document.getElementById("char-count");
  if (el) el.textContent = `${inputEl.value.length} characters`;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (isSubmitting) return;

  const trimmed = inputEl.value.trim();
  if (!trimmed) {
    showError("Blank message", "Please enter or select a non-empty message before classifying.");
    inputEl.focus();
    return;
  }

  isSubmitting = true;
  submitBtn.disabled = true;
  showOnly(loadingBox);

  const payload = { message: inputEl.value };
<<<<<<< HEAD
  if (modelEl.value) {
=======
  if (modelEl && modelEl.value) {
>>>>>>> d8e841c (chore: clean up temporary logs and finalize spam classifier changes)
    payload.optional_model = modelEl.value;
  }

  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail =
        typeof data.detail === "string"
          ? data.detail
          : "Unable to classify message. Check that the API server and model artifact are running.";
      showError(`Request failed (${response.status})`, detail);
      return;
    }

    const isSpam = Boolean(data.is_spam);
    const verdict = (data.prediction || (isSpam ? "spam" : "ham")).toUpperCase();
    const spamProb = Number(data.spam_probability ?? 0);
    const confScore = Number(data.confidence_score ?? 0);

    resultBox.classList.remove("result-spam", "result-ham");
    resultBox.classList.add(isSpam ? "result-spam" : "result-ham");

    verdictBadge.textContent = verdict;
    modelUsedText.textContent = `Model: ${data.model_used || "default"}`;
    spamProbVal.textContent = `${(spamProb * 100).toFixed(2)}%`;
    confidenceVal.textContent = `${(confScore * 100).toFixed(2)}%`;
    isSpamVal.textContent = isSpam ? "Yes" : "No";

    showOnly(resultBox);
    animateResultReveal();
  } catch (err) {
    showError(
      "Connection error",
      `Could not reach ${API_BASE}/predict. Ensure the API server is running and CORS allows this origin.`
    );
  } finally {
    isSubmitting = false;
    submitBtn.disabled = false;
  }
});

updateCharCount();
