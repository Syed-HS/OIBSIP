from pathlib import Path
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
from sklearn.model_selection import train_test_split


def ensure_nltk_resources() -> None:
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


ensure_nltk_resources()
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


def load_and_audit_dataset(data_dir: Path, drop_duplicates_rows: bool = True) -> tuple[pd.DataFrame, dict]:
    tsv_path = data_dir / "SMSSpamCollection"
    csv_path = data_dir / "spam.csv"

    if tsv_path.exists():
        df = pd.read_csv(tsv_path, sep="\t", names=["label", "message"], encoding="latin-1")
    elif csv_path.exists():
        raw_df = pd.read_csv(csv_path, encoding="latin-1")
        rename_map = {}
        if "v1" in raw_df.columns:
            rename_map["v1"] = "label"
        if "v2" in raw_df.columns:
            rename_map["v2"] = "message"
        df = raw_df.rename(columns=rename_map)[["label", "message"]]
    else:
        raise FileNotFoundError(
            f"Dataset not found in {data_dir}. Expected SMSSpamCollection or spam.csv."
        )

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str)

    counts = df["label"].value_counts().to_dict()
    total = len(df)
    percentages = {k: round((v / total) * 100, 2) for k, v in counts.items()} if total else {}

    audit = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": counts,
        "class_percentages": percentages,
    }

    working_df = df.drop_duplicates().reset_index(drop=True) if drop_duplicates_rows else df.copy()
    return working_df, audit


def split_and_preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    X_train_clean = X_train.apply(preprocess_text)
    X_test_clean = X_test.apply(preprocess_text)
    return X_train, X_test, y_train, y_test, X_train_clean, X_test_clean


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_df, summary = load_and_audit_dataset(project_root / "data")
    X_tr, X_te, y_tr, y_te, X_tr_c, X_te_c = split_and_preprocess(data_df)
    print("Audit:", summary)
    print(f"Train size: {len(X_tr)} | Test size: {len(X_te)}")
