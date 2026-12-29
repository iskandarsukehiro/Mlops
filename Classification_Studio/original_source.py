# app.py
import io
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from scipy.sparse import hstack

# Optional PDF support
try:
    import pdfplumber
    PDFPLUMBER_OK = True
except Exception:
    PDFPLUMBER_OK = False


# -----------------------------
# Helpers
# -----------------------------
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return " ".join(tokens)

def safe_len(text: str) -> int:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return len(text)

def punct_count(text: str) -> int:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return sum(1 for ch in text if ch in "!.,;?")

@st.cache_data(show_spinner=False)
def load_csv_from_url(url: str) -> pd.DataFrame:
    return pd.read_csv(url, encoding="latin-1")

@st.cache_data(show_spinner=False)
def load_csv_upload(file) -> pd.DataFrame:
    return pd.read_csv(file, encoding="latin-1")

@st.cache_data(show_spinner=False)
def load_excel_upload(file) -> pd.DataFrame:
    return pd.read_excel(file)

@st.cache_data(show_spinner=False)
def extract_pdf_text(file_bytes: bytes) -> str:
    if not PDFPLUMBER_OK:
        raise RuntimeError("pdfplumber not installed. Run: pip install pdfplumber")
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = [(p.extract_text() or "") for p in pdf.pages]
    return "\n".join(pages)

def split_text_to_rows(text: str, mode: str = "lines", chunk_chars: int = 600) -> pd.DataFrame:
    """
    Convert extracted PDF text into multiple rows for batch prediction.
    mode:
      - 'lines': each non-empty line becomes a row
      - 'chunks': fixed-size character chunks become rows
    """
    if mode == "lines":
        rows = [ln.strip() for ln in text.splitlines() if ln and ln.strip()]
    else:
        t = re.sub(r"\s+", " ", text).strip()
        rows = [t[i:i+chunk_chars] for i in range(0, len(t), chunk_chars)] if t else []
    return pd.DataFrame({"text": rows})

def build_features(df: pd.DataFrame, text_col: str, max_features: int):
    df = df.copy()
    df["text_raw"] = df[text_col].astype(str)
    df["clean_text"] = df["text_raw"].apply(clean_text)
    df["text_length"] = df["text_raw"].apply(safe_len)
    df["punctuation_count"] = df["text_raw"].apply(punct_count)

    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_text = vec.fit_transform(df["clean_text"])

    X_add = df[["text_length", "punctuation_count"]].to_numpy()
    X = hstack((X_text, X_add))
    return X, vec, df

def transform_features(df: pd.DataFrame, text_col: str, vec: TfidfVectorizer):
    df = df.copy()
    df["text_raw"] = df[text_col].astype(str)
    df["clean_text"] = df["text_raw"].apply(clean_text)
    df["text_length"] = df["text_raw"].apply(safe_len)
    df["punctuation_count"] = df["text_raw"].apply(punct_count)

    X_text = vec.transform(df["clean_text"])
    X_add = df[["text_length", "punctuation_count"]].to_numpy()
    X = hstack((X_text, X_add))
    return X, df

def make_model(model_name: str, random_state: int, n_estimators: int):
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=2000)
    if model_name == "Linear SVM (LinearSVC)":
        return LinearSVC()
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    raise ValueError("Unknown model")


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="General Text Classification Studio", layout="wide")
st.title("General Text Classification Studio")
st.caption("Train any label/class on text data. Load from URL/CSV/Excel; Predict from text/CSV/Excel/PDF.")

# Session
for k in ["model", "vectorizer", "text_col", "label_col", "label_encoder"]:
    if k not in st.session_state:
        st.session_state[k] = None

with st.sidebar:
    st.header("1) Training Data")
    source = st.radio("Choose data input", ["Upload CSV/Excel", "URL (CSV)"], index=0)
    df_train = None

    if source == "Upload CSV/Excel":
        up = st.file_uploader("Upload training dataset", type=["csv", "xlsx"])
        if up is not None:
            if up.name.lower().endswith(".csv"):
                df_train = load_csv_upload(up)
            else:
                df_train = load_excel_upload(up)
    else:
        url = st.text_input("Paste CSV URL")
        if url.strip():
            try:
                df_train = load_csv_from_url(url.strip())
            except Exception as e:
                st.error(f"Cannot load URL: {e}")

    st.divider()
    st.header("2) Model & Vectorizer")
    max_features = st.slider("TF-IDF max_features", 500, 20000, 3000, step=500)
    model_name = st.selectbox("Classifier", ["Logistic Regression", "Linear SVM (LinearSVC)", "Random Forest"])
    n_estimators = st.slider("Random Forest trees (if selected)", 50, 800, 200, step=50)
    test_size = st.slider("Test split", 0.1, 0.5, 0.2, step=0.05)
    random_state = st.number_input("Random state", value=42, step=1)

tabs = st.tabs(["📌 Data Setup", "📊 EDA", "🤖 Train & Evaluate", "🔮 Predict"])


# -----------------------------
# Data Setup
# -----------------------------
with tabs[0]:
    if df_train is None:
        st.info("Upload a dataset (CSV/Excel) or provide a CSV URL to start.")
    else:
        st.subheader("Dataset Preview")
        st.dataframe(df_train.head(30), use_container_width=True)

        cols = list(df_train.columns)
        c1, c2 = st.columns(2)

        with c1:
            label_col = st.selectbox("Select LABEL column (target/class)", cols, index=0)
        with c2:
            text_col = st.selectbox("Select TEXT column (input text)", cols, index=min(1, len(cols)-1))

        st.session_state.label_col = label_col
        st.session_state.text_col = text_col

        df = df_train[[label_col, text_col]].copy()
        df.columns = ["label", "text"]
        df = df.dropna(subset=["label", "text"])

        st.write("Rows:", len(df))
        st.write("Unique labels:", df["label"].nunique())
        st.write("Label samples:", df["label"].astype(str).value_counts().head(10))


# -----------------------------
# EDA
# -----------------------------
with tabs[1]:
    if df_train is None or st.session_state.label_col is None or st.session_state.text_col is None:
        st.info("Go to Data Setup tab to pick label/text columns first.")
    else:
        label_col = st.session_state.label_col
        text_col = st.session_state.text_col

        df = df_train[[label_col, text_col]].copy()
        df.columns = ["label", "text"]
        df = df.dropna(subset=["label", "text"])
        df["text_length"] = df["text"].apply(safe_len)

        st.subheader("Class Distribution")
        fig1, ax1 = plt.subplots(figsize=(7, 4))
        df["label"].astype(str).value_counts().plot(kind="bar", ax=ax1)
        ax1.set_ylabel("Count")
        ax1.set_xlabel("Label")
        st.pyplot(fig1, clear_figure=True)

        st.subheader("Text Length Distribution (Overall)")
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        df["text_length"].hist(bins=40, ax=ax2)
        ax2.set_xlabel("Text length (chars)")
        ax2.set_ylabel("Frequency")
        st.pyplot(fig2, clear_figure=True)

        st.subheader("WordCloud by Label (Top 1–3 labels)")
        top_labels = df["label"].astype(str).value_counts().head(3).index.tolist()
        chosen = st.multiselect("Pick labels to generate wordcloud", top_labels, default=top_labels)

        cols_wc = st.columns(max(1, len(chosen)))
        for i, lab in enumerate(chosen):
            words = " ".join(df[df["label"].astype(str) == lab]["text"].astype(str).tolist())
            wc = WordCloud(width=700, height=320, background_color="white").generate(words or "text")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(f"Label: {lab}")
            cols_wc[i].pyplot(fig, clear_figure=True)


# -----------------------------
# Train & Evaluate
# -----------------------------
with tabs[2]:
    if df_train is None or st.session_state.label_col is None or st.session_state.text_col is None:
        st.info("Go to Data Setup tab to pick label/text columns first.")
    else:
        label_col = st.session_state.label_col
        if label_col is None:
            st.stop()
        text_col = st.session_state.text_col

        df = df_train[[label_col, text_col]].copy()
        df.columns = ["label", "text"]
        df = df.dropna(subset=["label", "text"]).copy()

        st.subheader("Train a Model")
        st.write("Rows:", len(df), "| Labels:", df["label"].nunique())

        if st.button("🚀 Train", type="primary"):
            with st.spinner("Training..."):
                X, vec, df_feat = build_features(df, "text", max_features=max_features)
                y = df_feat["label"].astype(str).to_numpy()

                # stratify only when possible
                stratify_y = y if len(np.unique(y)) > 1 else None

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=float(test_size), random_state=int(random_state), stratify=stratify_y
                )

                model = make_model(model_name, int(random_state), int(n_estimators))
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)

                st.session_state.model = model
                st.session_state.vectorizer = vec

            st.success(f"Training complete. Accuracy = {acc:.4f}")

            st.subheader("Classification Report")
            st.code(classification_report(y_test, y_pred))

            st.subheader("Confusion Matrix")
            labels_sorted = sorted(list(set(y_test) | set(y_pred)))
            cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm)
            ax.set_xticks(range(len(labels_sorted)))
            ax.set_yticks(range(len(labels_sorted)))
            ax.set_xticklabels(labels_sorted, rotation=45, ha="right")
            ax.set_yticklabels(labels_sorted)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            for (r, c), v in np.ndenumerate(cm):
                ax.text(c, r, str(v), ha="center", va="center")
            st.pyplot(fig, clear_figure=True)

        if st.session_state.model is not None:
            st.info("Model ready. Go to Predict tab.")


# -----------------------------
# Predict
# -----------------------------
with tabs[3]:
    if st.session_state.model is None or st.session_state.vectorizer is None:
        st.warning("Train the model first (Train & Evaluate tab).")
    else:
        model = st.session_state.model
        vec = st.session_state.vectorizer

        st.subheader("1) Predict Single Text")
        text_in = st.text_area("Enter text", height=140, placeholder="Paste any text here...")
        if st.button("Predict single text"):
            df_one = pd.DataFrame({"text": [text_in]})
            X1, _ = transform_features(df_one, "text", vec)
            pred = model.predict(X1)[0]
            st.success(f"Predicted label: **{pred}**")

        st.divider()
        st.subheader("2) Batch Prediction (CSV/Excel or PDF)")
        mode = st.radio("Batch input type", ["CSV/Excel", "PDF"], horizontal=True)

        if mode == "CSV/Excel":
            f = st.file_uploader("Upload CSV/XLSX for batch prediction", type=["csv", "xlsx"], key="batch_file")
            if f is not None:
                if f.name.lower().endswith(".csv"):
                    df_b = load_csv_upload(f)
                else:
                    df_b = load_excel_upload(f)

                st.dataframe(df_b.head(20), use_container_width=True)
                tcol = st.selectbox("Select TEXT column to classify", list(df_b.columns), index=0)

                if st.button("Run batch prediction"):
                    Xb, _ = transform_features(df_b, tcol, vec)
                    preds = model.predict(Xb)

                    out = df_b.copy()
                    out["pred_label"] = preds
                    st.success("Done.")
                    st.dataframe(out.head(50), use_container_width=True)

                    st.download_button(
                        "⬇️ Download predictions (CSV)",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="batch_predictions.csv",
                        mime="text/csv",
                    )

        else:
            if not PDFPLUMBER_OK:
                st.error("PDF needs pdfplumber. Install: pip install pdfplumber")
            else:
                pdf = st.file_uploader("Upload PDF for prediction", type=["pdf"], key="pdf_file")
                split_mode = st.selectbox("Split PDF text into rows by:", ["lines", "chunks"])
                chunk_chars = st.slider("Chunk size (chars) if chunks mode", 200, 2000, 600, step=100)

                if pdf is not None:
                    try:
                        text = extract_pdf_text(pdf.read())
                        df_pdf = split_text_to_rows(text, mode=split_mode, chunk_chars=int(chunk_chars))

                        st.write("Extracted rows:", len(df_pdf))
                        st.dataframe(df_pdf.head(30), use_container_width=True)

                        if st.button("Run PDF prediction"):
                            Xp, _ = transform_features(df_pdf, "text", vec)
                            preds = model.predict(Xp)

                            out = df_pdf.copy()
                            out["pred_label"] = preds
                            st.success("Done.")
                            st.dataframe(out.head(80), use_container_width=True)

                            st.download_button(
                                "⬇️ Download PDF predictions (CSV)",
                                data=out.to_csv(index=False).encode("utf-8"),
                                file_name="pdf_predictions.csv",
                                mime="text/csv",
                            )
                    except Exception as e:
                        st.error(f"PDF extraction failed: {e}")

st.markdown("---")
st.caption("General app: works with any label/class. Training requires labeled text data; PDF is best for unlabeled prediction.")
