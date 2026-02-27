import torch
from typing import Dict
from transformers import pipeline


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
# Zero-Shot Topic Classifier (Summary-Based)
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

    def classify_summary(self, summary_text: str) -> Dict:
        """
        Classifies topic based ONLY on summarized text
        """

        if not summary_text or len(summary_text.strip()) == 0:
            raise ValueError("Summary text cannot be empty.")

        result = self.classifier(
            summary_text,
            candidate_labels=TELECOM_TOPICS,
            multi_label=False,
        )

        return {
            "predicted_topic": result["labels"][0],
            "confidence": round(result["scores"][0], 4),
        }


# =========================================================
# Example Usage (For Testing)
# =========================================================
if __name__ == "__main__":

    # Example summary coming from Streamlit UI
    sample_summary = """
    Customer reports persistent slow internet speed despite multiple router resets.
    Troubleshooting steps were provided but issue remains unresolved and customer
    requests escalation.
    """

    classifier = ZeroShotTopicClassifier()
    prediction = classifier.classify_summary(sample_summary)

    print("\nPredicted Topic:", prediction["predicted_topic"])
    print("Confidence:", prediction["confidence"])
