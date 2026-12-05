from pathlib import Path
import re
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


class SpamPredictorService:
    def __init__(self, artifact_path: Path | None = None) -> None:
        root = Path(__file__).resolve().parent.parent
        self.artifact_path = artifact_path or (root / "artifacts" / "spam_pipeline.joblib")
        self.vectorizer = None
        self.models: dict = {}
        self.default_model: str = "LogisticRegression"
        self.is_loaded: bool = False
        self.load_artifact()

    def load_artifact(self) -> None:
        if not self.artifact_path.exists():
            self.is_loaded = False
            return
        payload = joblib.load(self.artifact_path)
        self.vectorizer = payload.get("vectorizer")
        self.models = payload.get("models", {})
        self.default_model = payload.get("default_model") or next(iter(self.models), "LogisticRegression")
        self.is_loaded = bool(self.vectorizer is not None and self.models)

    def predict(self, message: str, optional_model: str | None = None) -> dict:
        if not self.is_loaded:
            raise RuntimeError("Spam model artifact is not loaded.")

        model_name = optional_model if (optional_model and optional_model in self.models) else self.default_model
        if optional_model and optional_model not in self.models:
            raise ValueError(f"Unknown model '{optional_model}'. Available: {list(self.models.keys())}")

        clf = self.models[model_name]
        cleaned = preprocess_text(message)
        features = self.vectorizer.transform([cleaned])
        pred_label = str(clf.predict(features)[0]).lower()
        is_spam = pred_label == "spam"

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(features)[0]
            classes = [str(c).lower() for c in clf.classes_]
            spam_idx = classes.index("spam") if "spam" in classes else 1
            spam_prob = float(probs[spam_idx])
            confidence = float(max(probs))
        else:
            spam_prob = 1.0 if is_spam else 0.0
            confidence = 1.0

        return {
            "prediction": "spam" if is_spam else "ham",
            "is_spam": is_spam,
            "spam_probability": round(spam_prob, 4),
            "confidence_score": round(confidence, 4),
            "model_used": model_name,
        }

def has_loaded_model(svc: SpamPredictorService) -> bool:
    return bool(getattr(svc, "is_loaded", False))

def format_percentage(score: float) -> str:
    return f"{max(0.0, min(1.0, float(score))) * 100:.2f}%"

def normalize_whitespace(text: str) -> str:
    return " ".join(str(text).split())

def list_available_models(svc: SpamPredictorService) -> list[str]:
    return list(getattr(svc, "models", {}).keys())
