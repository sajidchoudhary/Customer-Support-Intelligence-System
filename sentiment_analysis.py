import json
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F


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
            raise ValueError("Input data must be a list of conversations")

        return data


# =========================================================
# Emotion Model with Sliding Window Support
# =========================================================
class EmotionModel:
    def __init__(
        self,
        model_name="j-hartmann/emotion-english-distilroberta-base",
        chunk_size=400,
        stride=200,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Emotion Model on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(
            self.device
        )

        self.chunk_size = chunk_size
        self.stride = stride
        self.max_model_tokens = 512

    # ---------------------------------------------
    # Predict for short text
    # ---------------------------------------------
    def _predict_single_chunk(self, text: str):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_model_tokens,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = F.softmax(outputs.logits, dim=1)
        return probs.squeeze(0)

    # ---------------------------------------------
    # Predict with Sliding Window for long text
    # ---------------------------------------------
    def predict_emotion(self, text: str) -> Dict:

        if not text.strip():
            return {"emotion": "neutral", "confidence": 0.0}

        tokens = self.tokenizer.encode(text)

        # If text fits model limit → normal prediction
        if len(tokens) <= self.max_model_tokens:
            probs = self._predict_single_chunk(text)

        else:
            # Sliding window chunking
            all_probs = []

            for i in range(0, len(tokens), self.stride):
                chunk_tokens = tokens[i : i + self.chunk_size]

                if len(chunk_tokens) == 0:
                    continue

                chunk_text = self.tokenizer.decode(chunk_tokens)
                chunk_probs = self._predict_single_chunk(chunk_text)
                all_probs.append(chunk_probs)

                if i + self.chunk_size >= len(tokens):
                    break

            # Average probabilities across chunks
            probs = torch.stack(all_probs).mean(dim=0)

        confidence, predicted_class = torch.max(probs, dim=0)
        emotion_label = self.model.config.id2label[predicted_class.item()]

        return {
            "emotion": emotion_label,
            "confidence": round(confidence.item(), 4),
        }


# =========================================================
# Business Mapping
# =========================================================
class EmotionMapper:
    @staticmethod
    def map_to_business_label(emotion: str) -> str:

        if emotion in ["anger", "disgust", "sadness", "fear"]:
            return "ANGRY"

        elif emotion in ["joy"]:
            return "CALM"

        elif emotion in ["neutral"]:
            return "NEUTRAL"

        else:
            return "NEUTRAL"


# =========================================================
# Emotion Pipeline
# =========================================================
class ConversationEmotionPipeline:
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
# Execution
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
            "Agent Emotion:",
            r["agent_emotion"],
            "| Confidence:",
            r["agent_confidence"],
        )
        print("-" * 60)
