from pathlib import Path
import re
from typing import Any
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def _ensure_nltk() -> None:
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk()
_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def _resolve_default_artifact() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent / "artifacts" / "spam_pipeline.joblib",
        Path("artifacts/spam_pipeline.joblib"),
        Path("spam-classifier/artifacts/spam_pipeline.joblib"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def preprocess_text(text: str) -> str:
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = [
        _LEMMATIZER.lemmatize(tok)
        for tok in cleaned.split()
        if tok not in _STOP_WORDS and len(tok) > 1
    ]
    return " ".join(tokens)


class SpamClassifierService:
    def __init__(self, artifact_path: Path | None = None) -> None:
        self.artifact_path = Path(artifact_path) if artifact_path else _resolve_default_artifact()
        self.vectorizer: Any = None
        self.models: dict[str, Any] = {}
        self.default_model: str | None = None
        self._loaded: bool = False

    def load(self) -> None:
        if not self.artifact_path.exists():
            self._loaded = False
            raise FileNotFoundError(f"Model artifact not found at {self.artifact_path}")
        payload = joblib.load(self.artifact_path)
        self.vectorizer = payload["vectorizer"]
        self.models = dict(payload["models"])
        self.default_model = payload.get("default_model") or next(iter(self.models))
        self._loaded = bool(self.vectorizer is not None and self.models)

    load_artifact = load

    @property
    def is_loaded(self) -> bool:
        return bool(self._loaded and self.vectorizer is not None and self.models)

    def predict(self, message: str, model_name: str | None = None) -> dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Spam model artifact is not loaded.")

        chosen_model_name = model_name or self.default_model
        if chosen_model_name not in self.models:
            raise ValueError(
                f"Unknown model '{chosen_model_name}'. Available: {list(self.models.keys())}"
            )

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


def format_percentage(score: float) -> str:
    return f"{max(0.0, min(1.0, float(score))) * 100:.2f}%"
