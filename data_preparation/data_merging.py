import pandas as pd
import json

# Read Excel file
df = pd.read_excel(
    r"D:\2026NewWork\EmailSummarizationSentimentAnalysisTopicModeling\Data\airtel_email_data.xlsx",
    engine="openpyxl",
)

# Sort properly (important)
df = df.sort_values(by=["conversation_id", "message_id"])

# Group by conversation_id
grouped = df.groupby("conversation_id")

final_data = []

for conv_id, group in grouped:

    conversation_dict = {"conversation_id": int(conv_id), "conversation": []}

    for _, row in group.iterrows():
        conversation_dict["conversation"].append(
            {"speaker": row["speaker"], "text": row["message_text"]}
        )

    final_data.append(conversation_dict)

# Save to JSON file
with open(
    "data_preparation/airtel_email_structured_data.json", "w", encoding="utf-8"
) as f:
    json.dump(final_data, f, indent=4, ensure_ascii=False)

print("JSON file created successfully!")
