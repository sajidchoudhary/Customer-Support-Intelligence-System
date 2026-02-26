# app.py

import streamlit as st
import json

from summarization import ConversationSummarizationPipeline
from sentiment_analysis import ConversationEmotionPipeline
from topic_modeling import ConversationTopicPipeline


# =========================================================
# Streamlit Config
# =========================================================
st.set_page_config(page_title="Customer Support AI", layout="wide")
st.title("📞 Customer Support Intelligence Dashboard")

st.markdown("Paste conversation JSON (list of messages) below:")

# Default example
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

        # Convert into pipeline format
        structured_input = [
            {"conversation_id": 1, "conversation": conversation_messages}
        ]

        # =============================
        # Run Summarization
        # =============================
        summarizer = ConversationSummarizationPipeline(data=structured_input)
        summary_result = summarizer.run()[0]["summary"]

        # =============================
        # Run Sentiment
        # =============================
        sentiment_pipeline = ConversationEmotionPipeline(data=structured_input)
        sentiment_result = sentiment_pipeline.run()[0]

        # =============================
        # Run Topic Classification
        # =============================
        topic_pipeline = ConversationTopicPipeline(data=structured_input)
        topic_result = topic_pipeline.run()[0]

        # =============================
        # Display Results
        # =============================
        st.subheader("📝 Summary")
        st.write(summary_result)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("👤 Customer Emotion")
            st.write(sentiment_result["customer_emotion"])

        with col2:
            st.subheader("🎧 Agent Emotion")
            st.write(sentiment_result["agent_emotion"])

        st.subheader("🏷 Predicted Topic")
        st.write(f"{topic_result['predicted_topic']}")

    except Exception as e:
        st.error(f"Error: {e}")
