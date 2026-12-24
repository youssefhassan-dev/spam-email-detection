import os
import re
import joblib
import streamlit as st

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

def clean_txt(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  
    text = text.strip()
    return text


@st.cache_resource
def load_artifacts(weights):
    return joblib.load(weights)


def predict(message: str, pipeline):
    cleaned = clean_txt(message)
    batch = [cleaned]

    pred = pipeline.predict(batch)[0]
    is_spam = str(pred).strip().lower() in {"1", "spam", "true"}

    prob = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(batch)[0]

        classes = getattr(pipeline, "classes_", None)
        if classes is None and hasattr(pipeline, "named_steps"):
            final_step = list(pipeline.named_steps.values())[-1]
            classes = getattr(final_step, "classes_", None)

        class_list = [] if classes is None else list(classes)
        lower_classes = [str(c).strip().lower() for c in class_list]

        if "spam" in lower_classes:
            prob = float(probs[lower_classes.index("spam")])
        elif "1" in lower_classes:
            prob = float(probs[lower_classes.index("1")])
        elif len(probs) > 0:
            prob = float(max(probs)) if is_spam else float(1.0 - max(probs))

    return is_spam, prob, cleaned


st.title("📩 SMS Spam Detector")
st.write("Paste an SMS message below to check whether it is **Spam** or **Not Spam (Ham)**.")

sample = st.selectbox(
    "Or try a sample message:",
    [
        "",
        "WINNER!! You have been selected for a $1,000 cash prize. Reply YES to claim.",
        "Hey, are we still meeting for coffee at 5pm?",
        "URGENT: Your bank account is suspended. Verify at http://bit.ly/example",
    ],
)

sms_text = st.text_area(
    "SMS message",
    value=sample,
    height=130,
    placeholder="Type or paste an SMS message here...",
)

show_cleaned = st.checkbox("Show cleaned text", value=False)

if st.button("Predict", type="primary"):
    if not sms_text.strip():
        st.warning("Please enter an SMS message first.")
    else:
        try:
            path = os.path.join(os.getcwd(),"weights","spam_classifier.pkl")
            model = load_artifacts(path)
            is_spam, prob, cleaned = predict(sms_text, model)

            if is_spam:
                st.error("🚨 **Spam**")
            else:
                st.success("✅ **Not Spam (Ham)**")

            if prob is not None:
                st.metric("Spam confidence", f"{prob * 100:.1f}%")

            if show_cleaned:
                st.caption("Cleaned text sent to model:")
                st.code(cleaned, language="text")

        except FileNotFoundError as exc:
            st.error(f"Missing model/vectorizer file: {exc}. Update `load_artifacts()` with your paths.")