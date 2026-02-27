# app.py

import streamlit as st
import json

from summarization import ConversationSummarizationPipeline
from sentiment_analysis import ConversationEmotionPipeline
from topic_modeling import ZeroShotTopicClassifier


# =========================================================
# Streamlit Config
# =========================================================
st.set_page_config(page_title="Customer Support AI", layout="wide")
st.title("📞 Customer Support Intelligence Dashboard")

st.markdown("Paste conversation JSON (list of messages) below:")


# =========================================================
# Cache Heavy Models (IMPORTANT 🚀)
# =========================================================
@st.cache_resource
def load_summarizer():
    return ConversationSummarizationPipeline(data=None)


@st.cache_resource
def load_emotion_pipeline():
    return ConversationEmotionPipeline(data=None)


@st.cache_resource
def load_topic_classifier():
    return ZeroShotTopicClassifier()


# =========================================================
# Default Example
# =========================================================
default_input = """
[
    {
        "speaker": "customer",
        "text": "I would like to request cancellation of my Airtel Xstream Fiber broadband connection as I am relocating next month. Please initiate disconnection and refund for the unused period."
    },
    {
        "speaker": "agent",
        "text": "We are sorry to hear that you wish to cancel the connection. Would you like to consider relocation of the service instead?"
    },
    {
        "speaker": "customer",
        "text": "Relocation is not possible as Airtel is not available in my new location. Please proceed with cancellation and confirm refund timeline."
    },
    {
        "speaker": "agent",
        "text": "Your disconnection request has been registered. The refund for unused validity will be processed within 7 working days after equipment collection."
    }
]
"""

conversation_input = st.text_area(
    "Conversation JSON",
    value=default_input,
    height=300,
)


# =========================================================
# Analyze Button
# =========================================================
if st.button("Analyze Conversation"):

    try:
        conversation_messages = json.loads(conversation_input)

        structured_input = [
            {"conversation_id": 1, "conversation": conversation_messages}
        ]

        # Load Cached Models
        summarizer = load_summarizer()
        emotion_pipeline = load_emotion_pipeline()
        topic_classifier = load_topic_classifier()

        # =============================
        # Summarization
        # =============================
        summarizer.data_loader.data = structured_input
        summary_output = summarizer.run()[0]

        summary_text = summary_output["summary"]

        # =============================
        # Emotion Detection
        # =============================
        emotion_pipeline.data_loader.data = structured_input
        emotion_result = emotion_pipeline.run()[0]

        # =============================
        # Topic Classification (on summary)
        # =============================
        topic_result = topic_classifier.classify_summary(summary_text)

        # =============================
        # Display Results
        # =============================
        st.subheader("📝 Conversation Summary")
        st.write(summary_text)
        st.caption(f"Original Tokens: {summary_output['original_token_count']}")

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("👤 Customer Emotion")
            st.write(f"Emotion: {emotion_result['customer_emotion']}")
            st.write(f"Confidence: {emotion_result['customer_confidence']}")

        with col2:
            st.subheader("🎧 Agent Emotion")
            st.write(f"Emotion: {emotion_result['agent_emotion']}")
            st.write(f"Confidence: {emotion_result['agent_confidence']}")

        st.divider()

        st.subheader("🏷 Predicted Topic (From Summary)")
        st.write(f"Topic: {topic_result['predicted_topic']}")
        st.write(f"Confidence: {topic_result['confidence']}")

    except Exception as e:
        st.error(f"Error: {e}")
