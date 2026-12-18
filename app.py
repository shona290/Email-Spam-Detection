import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==========================================
# PAGE CONFIG & CUSTOM CSS
# ==========================================
st.set_page_config(
    page_title="SpamShield AI — Email & SMS Threat Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { margin: 0; font-size: 2rem; color: #ffffff; }
    .main-header p { margin: 0.4rem 0 0 0; color: #cbd5e1; font-size: 1rem; }
    .spam-badge {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 1rem 1.2rem;
        border-left: 6px solid #dc2626;
        border-radius: 8px;
        font-size: 1.15rem;
        font-weight: 600;
    }
    .ham-badge {
        background-color: #dcfce7;
        color: #166534;
        padding: 1rem 1.2rem;
        border-left: 6px solid #16a34a;
        border-radius: 8px;
        font-size: 1.15rem;
        font-weight: 600;
    }
    .trigger-word {
        background-color: #fecaca;
        color: #7f1d1d;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
    .safe-word {
        background-color: #bbf7d0;
        color: #14532d;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# TEXT PREPROCESSING
# ==========================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'^subject:\s*', '', text)
    text = re.sub(r'http\S+|www\S+', ' urltoken ', text)
    text = re.sub(r'\d+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ==========================================
# LOAD DATA & TRAIN MODELS (CACHED)
# ==========================================
@st.cache_resource(show_spinner="Training SpamShield AI models...")
def load_and_train():
    url = "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
    df = pd.read_csv(url, encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'text']
    df['spam'] = df['label'].map({'ham': 0, 'spam': 1})
    df.drop_duplicates(inplace=True)
    df['cleaned_text'] = df['text'].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['spam'], test_size=0.2, random_state=42, stratify=df['spam']
    )

    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_preds = nb_model.predict(X_test_tfidf)

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_tfidf, y_train)
    lr_preds = lr_model.predict(X_test_tfidf)

    metrics = {
        "Naive Bayes": {
            "Accuracy": accuracy_score(y_test, nb_preds),
            "Precision": precision_score(y_test, nb_preds),
            "Recall": recall_score(y_test, nb_preds),
            "F1": f1_score(y_test, nb_preds),
            "CM": confusion_matrix(y_test, nb_preds),
        },
        "Logistic Regression": {
            "Accuracy": accuracy_score(y_test, lr_preds),
            "Precision": precision_score(y_test, lr_preds),
            "Recall": recall_score(y_test, lr_preds),
            "F1": f1_score(y_test, lr_preds),
            "CM": confusion_matrix(y_test, lr_preds),
        }
    }

    # Feature log-prob ratios for Naive Bayes word explainability
    feature_names = np.array(vectorizer.get_feature_names_out())
    spam_ratio = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
    word_scores = dict(zip(feature_names, spam_ratio))

    return df, vectorizer, nb_model, lr_model, metrics, word_scores

df, vectorizer, nb_model, lr_model, metrics, word_scores = load_and_train()

# ==========================================
# HEADER & SIDEBAR
# ==========================================
st.markdown("""
<div class="main-header">
    <h1>🛡️ SpamShield AI</h1>
    <p>Machine Learning Email & SMS Threat Detection Suite — Dual-Model Consensus, Word Explainability & Batch Scanning</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Engine Settings")
    selected_model_name = st.radio(
        "Primary Classifier",
        ["Multinomial Naive Bayes", "Logistic Regression"],
        index=0
    )
    primary_model = nb_model if selected_model_name == "Multinomial Naive Bayes" else lr_model

    st.divider()
    st.subheader("📊 Dataset Snapshot")
    total_msgs = len(df)
    spam_count = int(df['spam'].sum())
    ham_count = total_msgs - spam_count
    st.write(f"**Total Unique Messages:** {total_msgs:,}")
    st.write(f"**Legitimate (Ham):** {ham_count:,} ({ham_count/total_msgs*100:.1f}%)")
    st.write(f"**Spam Threats:** {spam_count:,} ({spam_count/total_msgs*100:.1f}%)")

    st.divider()
    st.caption("Built with Python, Scikit-learn, TF-IDF & Streamlit")

# ==========================================
# MAIN TABS
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Live Scanner",
    "📂 Batch CSV Scanner",
    "📈 Model Analytics",
    "🧠 Explainability"
])

# --- TAB 1: LIVE SCANNER ---
with tab1:
    st.subheader("Scan a Single Email or Message")
    col_s1, col_s2, col_s3 = st.columns(3)
    if col_s1.button("🚨 Try Phishing Scam", use_container_width=True):
        st.session_state["sample_text"] = "URGENT! Your bank account will be suspended. Click http://verify-now-secure.com immediately to claim your $1,000 gift card!"
    if col_s2.button("🎰 Try Lottery Spam", use_container_width=True):
        st.session_state["sample_text"] = "WINNER!! You have been selected to receive a FREE iPhone prize! Call 0800-555-999 now to claim your cash reward."
    if col_s3.button("✅ Try Legitimate Email", use_container_width=True):
        st.session_state["sample_text"] = "Hi team, just a quick reminder about our project review meeting tomorrow at 3 PM. Please share your updated slides."

    user_input = st.text_area(
        "Paste email subject or message body here:",
        value=st.session_state.get("sample_text", ""),
        height=140,
        placeholder="Type or paste a message to analyze..."
    )

    if st.button("🚀 Analyze Message", type="primary"):
        if not user_input.strip():
            st.warning("Please enter a message or click one of the sample buttons above.")
        else:
            cleaned = clean_text(user_input)
            vec = vectorizer.transform([cleaned])

            nb_pred = nb_model.predict(vec)[0]
            nb_prob = nb_model.predict_proba(vec)[0][1] * 100

            lr_pred = lr_model.predict(vec)[0]
            lr_prob = lr_model.predict_proba(vec)[0][1] * 100

            active_pred = nb_pred if selected_model_name == "Multinomial Naive Bayes" else lr_pred
            active_spam_prob = nb_prob if selected_model_name == "Multinomial Naive Bayes" else lr_prob

            st.markdown("---")
            if active_pred == 1:
                st.markdown(f'<div class="spam-badge">🚨 THREAT DETECTED: SPAM ({active_spam_prob:.2f}% Spam Probability)</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="ham-badge">✅ SAFE MESSAGE: HAM ({100 - active_spam_prob:.2f}% Safe Confidence)</div>', unsafe_allow_html=True)

            st.write("")
            m1, m2, m3 = st.columns(3)
            m1.metric("Naive Bayes Spam Risk", f"{nb_prob:.1f}%", delta="SPAM" if nb_pred == 1 else "HAM", delta_color="inverse" if nb_pred == 1 else "normal")
            m2.metric("Logistic Regression Risk", f"{lr_prob:.1f}%", delta="SPAM" if lr_pred == 1 else "HAM", delta_color="inverse" if lr_pred == 1 else "normal")
            consensus = "Both Agree" if nb_pred == lr_pred else "Models Disagree"
            m3.metric("Model Consensus", consensus)

            # Word-level Highlighter
            st.markdown("#### 🔎 Word-Level Risk Breakdown")
            st.caption("Red = words strongly associated with spam | Green = words typically found in safe messages")
            highlighted = []
            for token in user_input.split():
                clean_tok = re.sub(r'[^a-zA-Z]', '', token).lower()
                score = word_scores.get(clean_tok, 0)
                if score > 1.0:
                    highlighted.append(f'<span class="trigger-word">{token}</span>')
                elif score < -1.0:
                    highlighted.append(f'<span class="safe-word">{token}</span>')
                else:
                    highlighted.append(token)
            st.markdown(" ".join(highlighted), unsafe_allow_html=True)

# --- TAB 2: BATCH CSV SCANNER ---
with tab2:
    st.subheader("Bulk Message Classification (CSV Upload)")
    st.write("Upload a `.csv` file containing a column named **`text`** (or select the column after uploading) to classify hundreds of messages at once.")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        text_col = st.selectbox("Select the column containing email/message text:", batch_df.columns)
        if st.button("Run Batch Scan", type="primary"):
            cleaned_col = batch_df[text_col].astype(str).apply(clean_text)
            vecs = vectorizer.transform(cleaned_col)
            preds = primary_model.predict(vecs)
            probs = primary_model.predict_proba(vecs)[:, 1] * 100

            result_df = batch_df.copy()
            result_df["Prediction"] = ["SPAM" if p == 1 else "HAM" for p in preds]
            result_df["Spam_Probability_%"] = np.round(probs, 2)

            st.success(f"Scanned {len(result_df)} messages! Found **{int(sum(preds))} spam threats**.")
            st.dataframe(result_df, use_container_width=True)

            csv_out = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Labeled Results CSV",
                data=csv_out,
                file_name="spam_scan_results.csv",
                mime="text/csv"
            )

# --- TAB 3: MODEL ANALYTICS ---
with tab3:
    st.subheader("Model Performance Comparison (80/20 Stratified Split)")

    comp_df = pd.DataFrame({
        "Model": ["Multinomial Naive Bayes", "Logistic Regression"],
        "Accuracy (%)": [round(metrics["Naive Bayes"]["Accuracy"]*100, 2), round(metrics["Logistic Regression"]["Accuracy"]*100, 2)],
        "Precision (%)": [round(metrics["Naive Bayes"]["Precision"]*100, 2), round(metrics["Logistic Regression"]["Precision"]*100, 2)],
        "Recall (%)": [round(metrics["Naive Bayes"]["Recall"]*100, 2), round(metrics["Logistic Regression"]["Recall"]*100, 2)],
        "F1-Score (%)": [round(metrics["Naive Bayes"]["F1"]*100, 2), round(metrics["Logistic Regression"]["F1"]*100, 2)],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(
            metrics["Naive Bayes"]["CM"], annot=True, fmt="d", cmap="Blues",
            xticklabels=["Pred Ham", "Pred Spam"],
            yticklabels=["Actual Ham", "Actual Spam"], ax=ax1
        )
        ax1.set_title("Confusion Matrix — Multinomial Naive Bayes")
        st.pyplot(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(
            metrics["Logistic Regression"]["CM"], annot=True, fmt="d", cmap="Greens",
            xticklabels=["Pred Ham", "Pred Spam"],
            yticklabels=["Actual Ham", "Actual Spam"], ax=ax2
        )
        ax2.set_title("Confusion Matrix — Logistic Regression")
        st.pyplot(fig2)

# --- TAB 4: EXPLAINABILITY ---
with tab4:
    st.subheader("Top Words Driving Spam Predictions")
    st.write("Extracted from the Multinomial Naive Bayes log-probability ratio across the TF-IDF vocabulary.")

    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
    top_spam = pd.DataFrame(sorted_words[:15], columns=["Word", "Spam Score"])

    fig3, ax3 = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=top_spam, x="Spam Score", y="Word", palette="Reds_r", ax=ax3)
    ax3.set_title("Top 15 Strongest Spam Indicator Words")
    st.pyplot(fig3)