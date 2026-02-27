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

    def prepare_conversations(self, raw_data: List[Dict]) -> List[Dict]:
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
# Recursive Hierarchical BART Summarizer
# =========================================================
class BartSummarizer:
    """
    Recursive hierarchical summarizer with dynamic length control
    """

    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model on {self.device}...")

        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name).to(
            self.device
        )

        self.max_model_tokens = 1024
        self.safe_chunk_limit = 900
        self.max_recursion_depth = 3

    # -----------------------------------------------------
    # Token Counter
    # -----------------------------------------------------
    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.tokenize(text))

    # -----------------------------------------------------
    # Dynamic Length Calculator
    # -----------------------------------------------------
    def get_dynamic_lengths(self, original_tokens: int):
        max_length = min(200, int(original_tokens * 0.25))
        max_length = max(60, max_length)  # ensure minimum meaningful summary
        min_length = int(max_length * 0.4)
        return max_length, min_length

    # -----------------------------------------------------
    # Message-Aware Chunking
    # -----------------------------------------------------
    def chunk_by_messages(self, text: str):
        messages = text.split("\n")

        chunks = []
        current_chunk = ""
        current_tokens = 0

        for msg in messages:
            msg_tokens = len(self.tokenizer.tokenize(msg))

            if current_tokens + msg_tokens > self.safe_chunk_limit:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = msg
                current_tokens = msg_tokens
            else:
                current_chunk += " " + msg
                current_tokens += msg_tokens

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    # -----------------------------------------------------
    # Single Summarization Pass
    # -----------------------------------------------------
    def summarize_once(self, text: str, max_length: int, min_length: int) -> str:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_model_tokens,
            truncation=True,
        ).to(self.device)

        summary_ids = self.model.generate(
            inputs["input_ids"],
            max_length=max_length,
            min_length=min_length,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True,
        )

        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # -----------------------------------------------------
    # Recursive Hierarchical Summarization
    # -----------------------------------------------------
    def recursive_summarize(
        self, text: str, original_tokens: int, depth: int = 0
    ) -> str:

        token_count = self.count_tokens(text)
        max_length, min_length = self.get_dynamic_lengths(original_tokens)

        # Base condition
        if token_count <= self.safe_chunk_limit:
            return self.summarize_once(text, max_length, min_length)

        # Safety stop
        if depth >= self.max_recursion_depth:
            print("Max recursion depth reached. Forcing final summarization.")
            return self.summarize_once(
                text[: self.safe_chunk_limit], max_length, min_length
            )

        print(f"Recursion Level {depth+1}: Splitting into chunks...")

        chunks = self.chunk_by_messages(text)
        chunk_summaries = []

        for idx, chunk in enumerate(chunks):
            print(f"Summarizing chunk {idx+1}/{len(chunks)} at level {depth+1}")
            chunk_summary = self.summarize_once(
                chunk, max_length=max_length, min_length=min_length
            )
            chunk_summaries.append(chunk_summary)

        combined_text = " ".join(chunk_summaries)

        return self.recursive_summarize(
            combined_text, original_tokens=original_tokens, depth=depth + 1
        )

    # -----------------------------------------------------
    # Public API
    # -----------------------------------------------------
    def hierarchical_summarize(self, full_text: str) -> Dict:

        original_tokens = self.count_tokens(full_text)

        final_summary = self.recursive_summarize(
            full_text, original_tokens=original_tokens
        )

        return {
            "summary": final_summary,
            "original_token_count": original_tokens,
        }


# =========================================================
# Main Pipeline
# =========================================================
class ConversationSummarizationPipeline:
    """
    Complete recursive hierarchical summarization pipeline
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

            print(f"\nSummarizing Conversation {conversation_id}...")

            result = self.summarizer.hierarchical_summarize(text)

            results.append(
                {
                    "conversation_id": conversation_id,
                    "summary": result["summary"],
                    "original_token_count": result["original_token_count"],
                }
            )

        return results


# =========================================================
# Execution Block
# =========================================================
if __name__ == "__main__":

    json_path = "data_preparation/airtel_email_structured_data.json"

    pipeline = ConversationSummarizationPipeline(file_path=json_path)

    summaries = pipeline.run()

    print("\n" + "=" * 80)

    for result in summaries:
        print(f"\nConversation ID: {result['conversation_id']}")
        print("Summary:")
        print(result["summary"])
        print("Original Token Count:", result["original_token_count"])
        print("-" * 80)
