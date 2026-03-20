import streamlit as st
import pickle
import time

# -------------------- LOAD MODEL --------------------
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="AI Spam Detection System",
    page_icon="🛡️",
    layout="wide"
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>

/* Background */
body {
    background: linear-gradient(135deg, #0f172a, #020617);
}

/* Main container */
.main {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: #e2e8f0;
}

/* Title */
.title {
    text-align: center;
    font-size: 50px;
    font-weight: bold;
    color: #38bdf8;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #94a3b8;
    margin-bottom: 30px;
}

/* Text area */
textarea {
    background-color: #020617 !important;
    color: #e2e8f0 !important;
    border-radius: 12px !important;
    border: 1px solid #334155 !important;
}

/* Button */
div.stButton > button {
    background: linear-gradient(90deg, #06b6d4, #3b82f6);
    color: white;
    font-weight: bold;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    border: none;
}

/* Result box */
.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

/* Spam */
.spam {
    background-color: #7f1d1d;
    color: #fecaca;
}

/* Ham */
.ham {
    background-color: #064e3b;
    color: #6ee7b7;
}

/* Footer */
.footer {
    text-align: center;
    margin-top: 50px;
    color: #64748b;
}

</style>
""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown('<div class="title">🛡️ AI Spam Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Advanced Machine Learning आधारित SMS Spam Classifier</div>', unsafe_allow_html=True)

st.write("---")

# -------------------- LAYOUT --------------------
col1, col2 = st.columns([2,1])

# -------------------- LEFT SIDE (INPUT) --------------------
with col1:
    st.markdown("### 📩 Enter Message")
    msg = st.text_area("", height=150)

    check = st.button("🚀 Analyze Message")

# -------------------- RIGHT SIDE (INFO PANEL) --------------------
with col2:
    st.markdown("### 📊 Model Info")
    st.info("""
    • Model: Logistic Regression  
    • Vectorizer: TF-IDF  
    • Accuracy: ~97%  
    • Type: NLP Classification  
    """)

# -------------------- PREDICTION --------------------
if check:
    if msg.strip() == "":
        st.warning("⚠️ Please enter a message first")
    else:
        with st.spinner("Analyzing message..."):
            time.sleep(1)

        x = vectorizer.transform([msg])
        pred = model.predict(x)[0]

        # Confidence (if available)
        try:
            prob = model.predict_proba(x)[0][1]
        except:
            prob = None

        st.write("## 🔍 Result")

        if pred == 1:
            st.markdown(
                f'<div class="result-box spam">🚨 SPAM MESSAGE DETECTED</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-box ham">✅ SAFE MESSAGE (HAM)</div>',
                unsafe_allow_html=True
            )

        # Confidence bar
        if prob:
            st.progress(int(prob * 100))
            st.write(f"Confidence Score: {prob:.2f}")

# -------------------- FOOTER --------------------
st.markdown('<div class="footer">Developed by Aman Maurya 🚀 | AI & ML Project</div>', unsafe_allow_html=True)