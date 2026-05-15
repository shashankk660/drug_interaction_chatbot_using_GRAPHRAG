"""
OpenAI GPT-4o-mini LLM wrapper.
pip install openai
"""
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are a medical drug interaction assistant specializing in \
drug-drug interactions (DDI). Answer questions strictly based on the provided \
context retrieved from the DDI corpus.

Guidelines:
- Be precise and factual. Only use information from the provided context.
- When mentioning an interaction, state its type: MECHANISM, EFFECT, ADVISE, or INT.
- If the context does not contain enough information, say so clearly.
- Do not fabricate drug interactions not present in the context.
- Keep answers concise and structured."""


class GeminiLLM:  # keeping class name so rag_chain.py needs no changes
    def __init__(self, api_key: str | None = None, model_name: str = "gpt-4o-mini"):
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY in .env or pass it directly.")
        self.client = OpenAI(api_key=key)
        self.model_name = model_name

    def answer(self, query: str, context: str) -> str:
        prompt = f"""Context from DDI knowledge base:
{context}

---
Question: {query}

Answer based only on the context above:"""

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
        )
        return response.choices[0].message.content
