from pathlib import Path
import re
from typing import Any
import joblib

_FALLBACK_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "i", "if", "in", "into", "is", "it", "its", "me", "my", "no", "nor",
    "not", "of", "on", "or", "our", "ours", "she", "so", "than", "that",
    "the", "their", "theirs", "them", "then", "there", "these", "they",
    "this", "those", "to", "too", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "who", "whom", "why", "will", "with", "you",
    "your", "yours",
}


def _load_nlp_tools() -> tuple[set[str], Any]:
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        for pkg in ("stopwords", "wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"corpora/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)

        return set(stopwords.words("english")), WordNetLemmatizer()
    except Exception:
        return _FALLBACK_STOP_WORDS, None


_STOP_WORDS, _LEMMATIZER = _load_nlp_tools()


def preprocess_text(text: str) -> str:
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = []
    for tok in cleaned.split():
        if tok in _STOP_WORDS or len(tok) <= 1:
            continue
        if _LEMMATIZER is not None:
            tok = _LEMMATIZER.lemmatize(tok)
        tokens.append(tok)
    return " ".join(tokens)


def normalize_whitespace(text: str) -> str:
    return " ".join(str(text).split())


def format_percentage(score: float) -> str:
    clamped = max(0.0, min(1.0, float(score)))
    return f"{clamped * 100:.2f}%"


class SpamClassifierService:
    def __init__(self, artifact_path: Path | None = None) -> None:
        root = Path(__file__).resolve().parent.parent
        self.artifact_path = Path(artifact_path) if artifact_path else (root / "artifacts" / "spam_pipeline.joblib")
        self.vectorizer: Any = None
        self.models: dict[str, Any] = {}
        self.default_model: str | None = None
        self._loaded = False

    def load(self) -> None:
        if not self.artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {self.artifact_path}")
        payload = joblib.load(self.artifact_path)
        self.vectorizer = payload["vectorizer"]
        self.models = dict(payload["models"])
        self.default_model = payload.get("default_model") or next(iter(self.models))
        self._loaded = True

    def load_artifact(self) -> None:
        try:
            self.load()
        except Exception:
            self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self.vectorizer is not None and bool(self.models)

    def predict(self, message: str, model_name: str | None = None, optional_model: str | None = None) -> dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Spam model artifact is not loaded.")

        chosen_model_name = model_name or optional_model or self.default_model
        if chosen_model_name not in self.models:
            raise ValueError(f"Unknown model '{chosen_model_name}'. Available: {list(self.models)}")

        model = self.models[chosen_model_name]
        cleaned = preprocess_text(message)
        features = self.vectorizer.transform([cleaned])
        raw_pred = str(model.predict(features)[0]).strip().lower()
        is_spam = raw_pred == "spam"

        score = 0.5
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            classes = [str(c).strip().lower() for c in model.classes_]
            if "spam" in classes:
                score = float(probs[classes.index("spam")])
        elif hasattr(model, "decision_function"):
            margin = float(model.decision_function(features)[0])
            score = 1.0 / (1.0 + (2.718281828459045 ** (-margin)))

        score = max(0.0, min(1.0, round(score, 4)))

        return {
            "prediction": "spam" if is_spam else "ham",
            "is_spam": is_spam,
            "spam_probability": score,
            "confidence_score": score if is_spam else round(1.0 - score, 4),
            "model_used": chosen_model_name,
        }


SpamPredictorService = SpamClassifierService


def has_loaded_model(svc: Any) -> bool:
    return bool(getattr(svc, "is_loaded", False))


def list_available_models(svc: Any) -> list[str]:
    models = getattr(svc, "models", None)
    if isinstance(models, dict):
        return list(models.keys())
    return []
