import json
from typing import List, Dict
from transformers import BartTokenizer, BartForConditionalGeneration
import torch


# =========================================================
# Data Loader
# =========================================================
class DataLoader:
    """
    Responsible for loading and preprocessing conversation data
    """

    def __init__(self, file_path: str = None, data: List[Dict] = None):
        self.file_path = file_path
        self.data = data

    def load_data(self) -> List[Dict]:
        """
        Loads JSON either from file or directly from memory
        """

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

    def prepare_conversations(self, raw_data: List[Dict]) -> List[Dict]:
        """
        Convert conversation list into single text block per conversation
        """
        processed_data = []

        for item in raw_data:
            conversation_id = item["conversation_id"]
            messages = item["conversation"]

            full_text = ""
            for msg in messages:
                speaker = msg["speaker"]
                text = msg["text"]
                full_text += f"{speaker.upper()}: {text}\n"

            processed_data.append(
                {"conversation_id": conversation_id, "text": full_text.strip()}
            )

        return processed_data


# =========================================================
# BART Summarizer
# =========================================================
class BartSummarizer:
    """
    Handles loading BART model and generating summaries
    """

    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading model on {self.device}...")

        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name).to(
            self.device
        )

    def summarize(self, text: str, max_length: int = 150, min_length: int = 40) -> str:

        inputs = self.tokenizer(
            text, return_tensors="pt", max_length=1024, truncation=True
        ).to(self.device)

        summary_ids = self.model.generate(
            inputs["input_ids"],
            max_length=max_length,
            min_length=min_length,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True,
        )

        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        return summary


# =========================================================
# Main Pipeline
# =========================================================
class ConversationSummarizationPipeline:
    """
    Complete summarization pipeline
    """

    def __init__(self, file_path: str = None, data: List[Dict] = None):
        self.data_loader = DataLoader(file_path=file_path, data=data)
        self.summarizer = BartSummarizer()

    def run(self) -> List[Dict]:

        raw_data = self.data_loader.load_data()
        processed_data = self.data_loader.prepare_conversations(raw_data)

        results = []

        for item in processed_data:
            conversation_id = item["conversation_id"]
            text = item["text"]

            print(f"Summarizing Conversation {conversation_id}...")

            summary = self.summarizer.summarize(text)

            results.append({"conversation_id": conversation_id, "summary": summary})

        return results


# =========================================================
# Execution Block
# =========================================================
if __name__ == "__main__":

    # Change this path if needed
    json_path = "data_preparation/airtel_email_structured_data.json"

    pipeline = ConversationSummarizationPipeline(file_path=json_path)

    summaries = pipeline.run()

    print("\n" + "=" * 60)

    for result in summaries:
        print(f"\nConversation ID: {result['conversation_id']}")
        print("Summary:")
        print(result["summary"])
        print("-" * 60)
