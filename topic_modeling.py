import json
from typing import List, Dict
from transformers import pipeline
import torch


# =========================================================
# Constants
# =========================================================
TELECOM_TOPICS = [
    "Internet connectivity issue",
    "Slow internet speed",
    "Router or hardware problem",
    "New installation or relocation request",
    "Billing or payment issue",
    "Plan or subscription problem",
    "Service outage in area",
    "Account or login issue",
    "Complaint escalation",
    "Connection cancellation or refund",
]


# =========================================================
# Data Loader
# =========================================================
class DataLoader:

    def __init__(self, file_path: str = None, data: List[Dict] = None):
        self.file_path = file_path
        self.data = data

    def load_data(self) -> List[Dict]:

        if self.file_path:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = self.data

        if isinstance(data, dict):
            data = [data]

        if not isinstance(data, list):
            raise ValueError("Input must be list of conversations")

        return data


# =========================================================
# Zero-Shot Topic Classifier
# =========================================================
class ZeroShotTopicClassifier:

    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1

        print("Loading Zero-Shot Topic Model...")
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=self.device,
        )

    def classify(self, text: str) -> Dict:

        result = self.classifier(
            text,
            candidate_labels=TELECOM_TOPICS,
            multi_label=False,  # IMPORTANT → only one topic
        )

        return {
            "topic": result["labels"][0],
            "confidence": round(result["scores"][0], 4),
        }


# =========================================================
# Topic Pipeline
# =========================================================
class ConversationTopicPipeline:

    def __init__(self, file_path: str = None, data: List[Dict] = None):
        self.data_loader = DataLoader(file_path=file_path, data=data)
        self.classifier = ZeroShotTopicClassifier()

    def run(self) -> List[Dict]:

        raw_data = self.data_loader.load_data()
        results = []

        for conversation in raw_data:

            conversation_id = conversation["conversation_id"]

            full_text = ""
            for msg in conversation["conversation"]:
                full_text += msg["text"] + " "

            print(f"Classifying Conversation {conversation_id}...")

            prediction = self.classifier.classify(full_text)

            results.append(
                {
                    "conversation_id": conversation_id,
                    "predicted_topic": prediction["topic"],
                    "confidence": prediction["confidence"],
                }
            )

        return results


# =========================================================
# Execution
# =========================================================
if __name__ == "__main__":

    json_path = "data_preparation/airtel_email_structured_data.json"

    pipeline = ConversationTopicPipeline(file_path=json_path)
    results = pipeline.run()

    print("\n" + "=" * 60)

    for r in results:
        print(f"\nConversation ID: {r['conversation_id']}")
        print("Predicted Topic:", r["predicted_topic"])
        print("Confidence:", r["confidence"])
        print("-" * 60)
