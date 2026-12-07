from pathlib import Path
import re
import joblib
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from wordcloud import WordCloud


def ensure_nltk_resources() -> None:
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in cleaned.split()
        if tok not in STOP_WORDS and len(tok) > 1
    ]
    return " ".join(tokens)


def load_dataset(data_dir: Path) -> pd.DataFrame:
    tsv_path = data_dir / "SMSSpamCollection"
    csv_path = data_dir / "spam.csv"

    if tsv_path.exists():
        df = pd.read_csv(
            tsv_path, sep="\t", names=["label", "message"], encoding="latin-1"
        )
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
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_dir)
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum())
    print("Duplicate rows:", int(df.duplicated().sum()))
    counts = df["label"].value_counts()
    pcts = (df["label"].value_counts(normalize=True) * 100).round(2)
    print("\nClass distribution:\n", pd.DataFrame({"count": counts, "pct": pcts}))

    df_clean = df.drop_duplicates().reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df_clean["message"],
        df_clean["label"],
        test_size=0.2,
        random_state=42,
        stratify=df_clean["label"],
    )

    X_train_clean = X_train.apply(preprocess_text)
    X_test_clean = X_test.apply(preprocess_text)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=5000, sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_clean)
    X_test_tfidf = vectorizer.transform(X_test_clean)

    models = {
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    }

    trained_models = {}
    for name, clf in models.items():
        clf.fit(X_train_tfidf, y_train)
        trained_models[name] = clf
        preds = clf.predict(X_test_tfidf)
        print(f"\n=== {name} ===")
        print("Accuracy :", round(accuracy_score(y_test, preds), 4))
        print("Precision:", round(precision_score(y_test, preds, pos_label="spam"), 4))
        print("Recall   :", round(recall_score(y_test, preds, pos_label="spam"), 4))
        print("F1-score :", round(f1_score(y_test, preds, pos_label="spam"), 4))
        print(
            "Confusion Matrix [ham, spam]:\n",
            confusion_matrix(y_test, preds, labels=["ham", "spam"]),
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, lbl, title in zip(
        axes, ["spam", "ham"], ["Spam WordCloud", "Ham WordCloud"]
    ):
        corpus = " ".join(X_train_clean[y_train == lbl])
        wc = WordCloud(
            width=700, height=350, background_color="white", max_words=100
        ).generate(corpus)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    wordcloud_path = artifacts_dir / "wordclouds.png"
    plt.savefig(wordcloud_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved WordClouds to {wordcloud_path}")

    artifact_path = artifacts_dir / "spam_pipeline.joblib"
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "models": trained_models,
            "default_model": "LogisticRegression",
        },
        artifact_path,
    )
    print(f"Saved pipeline artifact to {artifact_path}")


if __name__ == "__main__":
    main()
