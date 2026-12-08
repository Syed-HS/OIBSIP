from pathlib import Path
import re
from typing import Any
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "you", "your",
}


def _load_nlp_tools() -> tuple[set[str], WordNetLemmatizer | None]:
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
    try:
        sw = set(stopwords.words("english"))
    except Exception:
        sw = set(_FALLBACK_STOPWORDS)
    try:
        lem = WordNetLemmatizer()
        _ = lem.lemmatize("running")
    except Exception:
        lem = None
    return sw, lem


_STOP_WORDS, _LEMMATIZER = _load_nlp_tools()


def _resolve_default_artifact() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent / "artifacts" / "spam_pipeline.joblib",
        here.parent.parent / "spam-classifier" / "artifacts" / "spam_pipeline.joblib",
        Path("artifacts/spam_pipeline.joblib"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_ARTIFACT_PATH = _resolve_default_artifact()


def preprocess_text(text: str) -> str:
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = []
    for tok in cleaned.split():
        if tok in _STOP_WORDS or len(tok) <= 1:
            continue
        if _LEMMATIZER is not None:
            try:
                tok = _LEMMATIZER.lemmatize(tok)
            except Exception:
                pass
        tokens.append(tok)
    return " ".join(tokens)


def has_loaded_model(svc: Any) -> bool:
    return bool(getattr(svc, "is_loaded", False))


def format_percentage(score: float) -> str:
    clamped = max(0.0, min(1.0, float(score)))
    return f"{clamped * 100:.2f}%"


def _resolve_artifact_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    here = Path(__file__).resolve().parent.parent  # .../spam-classifier
    candidates = [
        here / "artifacts" / "spam_pipeline.joblib",
        here.parent / "artifacts" / "spam_pipeline.joblib",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


class SpamPredictorService:
    def __init__(self, artifact_path: Path | None = None) -> None:
<<<<<<< HEAD
        self.artifact_path = _resolve_artifact_path(artifact_path)
        self.vectorizer = None
        self.models: dict = {}
=======
        self.artifact_path = Path(artifact_path) if artifact_path else _resolve_default_artifact()
        self.vectorizer: Any = None
        self.models: dict[str, Any] = {}
>>>>>>> d8e841c (chore: clean up temporary logs and finalize spam classifier changes)
        self.default_model: str = "LogisticRegression"
        self.is_loaded: bool = False
        self.load_artifact()

    def load_artifact(self) -> None:
        self.artifact_path = _resolve_artifact_path(self.artifact_path)
        if not self.artifact_path.exists():
            self.artifact_path = _resolve_default_artifact()
        if not self.artifact_path.exists():
            self.is_loaded = False
            return
        payload = joblib.load(self.artifact_path)
        self.vectorizer = payload.get("vectorizer")
        self.models = dict(payload.get("models", {}))
        self.default_model = payload.get("default_model") or next(iter(self.models), "LogisticRegression")
        self.is_loaded = bool(self.vectorizer is not None and self.models)

    def predict(self, message: str, optional_model: str | None = None) -> dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Spam model artifact is not loaded.")

        model_name = optional_model if optional_model else self.default_model
        if model_name not in self.models:
            raise ValueError(f"Unknown model '{model_name}'. Available: {list(self.models.keys())}")

        clf = self.models[model_name]
        cleaned = preprocess_text(message)
        features = self.vectorizer.transform([cleaned])
        pred_label = str(clf.predict(features)[0]).strip().lower()
        is_spam = pred_label == "spam"

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(features)[0]
            classes = [str(c).strip().lower() for c in clf.classes_]
            spam_idx = classes.index("spam") if "spam" in classes else 1
            spam_prob = float(probs[spam_idx])
            confidence = float(max(probs))
        else:
            spam_prob = 1.0 if is_spam else 0.0
            confidence = 1.0

        return {
            "prediction": "spam" if is_spam else "ham",
            "is_spam": is_spam,
            "spam_probability": round(max(0.0, min(1.0, spam_prob)), 4),
            "confidence_score": round(max(0.0, min(1.0, confidence)), 4),
            "model_used": model_name,
        }
