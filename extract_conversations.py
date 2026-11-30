from pathlib import Path
import json
import urllib.request

base = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=OpenAssistant%2Foasst1"
    "&config=default&split=train"
)

messages = {}

for offset in range(0, 1000, 100):

    url = base + f"&offset={offset}&length=100"

    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.load(response)

    for item in payload["rows"]:
        row = item["row"]
        messages[row["message_id"]] = row

    conversations = []
    sources = []
    used = set()

    for answer in messages.values():

        if answer.get("role") != "assistant":
            continue

        parent = messages.get(answer.get("parent_id"))

        if not parent:
            continue

        if parent.get("role") != "prompter":
            continue

        if parent.get("parent_id") is not None:
            continue

        if parent.get("lang") != "en":
            continue

        if answer.get("lang") != "en":
            continue

        if parent["message_id"] in used:
            continue

        if parent.get("deleted") or answer.get("deleted"):
            continue

        question = parent["text"]
        response = answer["text"]

        if not question.strip() or not response.strip():
            continue

        conversations.append({
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": response}
            ]
        })

        sources.append({
            "question_id": parent["message_id"],
            "answer_id": answer["message_id"]
        })

        used.add(parent["message_id"])

        if len(conversations) == 3:
            break

    if len(conversations) == 3:
        break

assert len(conversations) == 3

Path("conversations.json").write_text(
    json.dumps(conversations, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

Path("conversation_sources.json").write_text(
    json.dumps({
        "dataset": "OpenAssistant/oasst1",
        "split": "train",
        "sources": sources
    }, indent=2),
    encoding="utf-8"
)

for i, conversation in enumerate(conversations, 1):

    print(f"\nCONVERSATION {i}")

    for message in conversation["messages"]:
        print(message["role"] + ":", message["content"])

print("\nTotal conversations:", len(conversations))
print("QUESTION-ANSWER LINKAGE: PASS")
print("CONVERSATIONS JSON: SAVED")
print("SOURCE TRACEABILITY: SAVED")
