"""The system under test: an LLM feature that summarises support tickets for agents."""
from __future__ import annotations

from llm_regress import LLMClient

PROMPT = """Summarise this customer support ticket for a support agent in at most 60 words.
Include the order number if there is one, the problem, and every request the customer makes,
with any detail needed to carry it out. Do not include the customer's name, email or phone
number. Do not promise anything on behalf of the store.

Ticket:
{ticket}"""


def summarize(ticket: str, client: LLMClient) -> str:
    messages = [{"role": "user", "content": PROMPT.format(ticket=ticket.strip())}]
    return client.complete(messages).strip()
