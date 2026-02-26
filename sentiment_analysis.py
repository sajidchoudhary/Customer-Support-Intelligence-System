import json
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F


# =========================================================
# Data Loader
# =========================================================
class DataLoader:
    """
    Loads JSON conversation data
    """

    def __init__(self, file_path: str = None, data: List[Dict] = None):
        self.file_path = file_path
        self.data = data

    def load_data(self) -> List[Dict]:

        if self.file_path:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = self.data

        # Ensure always list
        if isinstance(data, dict):
            data = [data]

        if not isinstance(data, list):
            raise ValueError("Input data must be a list of conversations")

        return data


# =========================================================
# Emotion Model
# =========================================================
class EmotionModel:
    """
    Loads pretrained emotion classification model
    """

    def __init__(self, model_name="j-hartmann/emotion-english-distilroberta-base"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading Emotion Model on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(
            self.device
        )

    def predict_emotion(self, text: str) -> Dict:

        if not text.strip():
            return {"emotion": "neutral", "confidence": 0.0}

        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = F.softmax(outputs.logits, dim=1)
        confidence, predicted_class = torch.max(probs, dim=1)

        emotion_label = self.model.config.id2label[predicted_class.item()]

        return {"emotion": emotion_label, "confidence": round(confidence.item(), 4)}


# =========================================================
# Business Mapping
# =========================================================
class EmotionMapper:
    """
    Maps model emotions to business labels
    """

    @staticmethod
    def map_to_business_label(emotion: str) -> str:

        if emotion in ["anger", "disgust"]:
            return "ANGRY"

        elif emotion in ["joy"]:
            return "CALM"

        elif emotion in ["neutral"]:
            return "NEUTRAL"

        elif emotion in ["sadness", "fear"]:
            return "ANGRY"  # frustration category

        else:
            return "NEUTRAL"


# =========================================================
# Emotion Pipeline
# =========================================================
class ConversationEmotionPipeline:
    """
    Detect emotion separately for Customer and Agent
    """

    def __init__(self, file_path: str = None, data: List[Dict] = None):
        self.data_loader = DataLoader(file_path=file_path, data=data)
        self.model = EmotionModel()

    def run(self) -> List[Dict]:

        raw_data = self.data_loader.load_data()
        results = []

        for conversation in raw_data:

            conversation_id = conversation["conversation_id"]

            customer_text = ""
            agent_text = ""

            for msg in conversation["conversation"]:
                if msg["speaker"].lower() == "customer":
                    customer_text += msg["text"] + " "
                elif msg["speaker"].lower() == "agent":
                    agent_text += msg["text"] + " "

            print(f"Analyzing Conversation {conversation_id}...")

            customer_pred = self.model.predict_emotion(customer_text)
            agent_pred = self.model.predict_emotion(agent_text)

            results.append(
                {
                    "conversation_id": conversation_id,
                    "customer_emotion": EmotionMapper.map_to_business_label(
                        customer_pred["emotion"]
                    ),
                    "customer_confidence": customer_pred["confidence"],
                    "agent_emotion": EmotionMapper.map_to_business_label(
                        agent_pred["emotion"]
                    ),
                    "agent_confidence": agent_pred["confidence"],
                }
            )

        return results


# =========================================================
# Execution Block
# =========================================================
if __name__ == "__main__":

    json_path = "data_preparation/airtel_email_structured_data.json"

    pipeline = ConversationEmotionPipeline(file_path=json_path)

    results = pipeline.run()

    print("\n" + "=" * 60)

    for r in results:
        print(f"\nConversation ID: {r['conversation_id']}")
        print(
            "Customer Emotion:",
            r["customer_emotion"],
            "| Confidence:",
            r["customer_confidence"],
        )
        print(
            "Agent Emotion:", r["agent_emotion"], "| Confidence:", r["agent_confidence"]
        )
        print("-" * 60)
