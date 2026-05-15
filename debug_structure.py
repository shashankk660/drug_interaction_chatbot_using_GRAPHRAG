"""Find a document with actual entities and relations to inspect field names."""
from datasets import load_dataset
import json

ds = load_dataset("bigbio/ddi_corpus", "ddi_corpus_source", split="train")

# find first doc with both entities and relations
for doc in ds:
    if doc["entities"] and doc["relations"]:
        print("=== TOP-LEVEL KEYS ===")
        print(list(doc.keys()))
        print("\n=== document_id ===")
        print(doc["document_id"])
        print("\n=== text (first 200 chars) ===")
        print(doc["text"][:200])
        print("\n=== entities[0] ===")
        print(json.dumps(doc["entities"][0], indent=2))
        print("\n=== relations[0] ===")
        print(json.dumps(doc["relations"][0], indent=2))
        break
