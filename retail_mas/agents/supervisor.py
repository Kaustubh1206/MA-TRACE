"""Classify a single retail support request."""

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from ..src.prompts import INTENT_PROMPT
from ..src.objects import Intent, IntentResult


def classify_intent(query: str, model: BaseChatModel | None) -> Intent:
    if model is not None:
        result = model.with_structured_output(IntentResult).invoke(
            [SystemMessage(content=INTENT_PROMPT), HumanMessage(content=query)]
        )
        return IntentResult.model_validate(result).intent

    # A small, reproducible offline baseline for direct, single-intent requests.
    query = query.casefold()
    matches = []
    if re.search(r"\b(?:cancel|cancellation)\b", query):
        matches.append("cancel_order")
    if re.search(r"\b(?:status|tracking|track|where)\b|\bhas (?:my|the) order (?:arrived|shipped)\b", query):
        matches.append("order_status")
    if re.search(r"\breturn\b", query):
        matches.append("return_product")
    if re.search(r"\brefund\b", query):
        if re.search(r"\b(?:eligible|eligibility|qualify|how much)\b", query):
            matches.append("refund_eligibility")
        elif re.search(r"\b(?:issue|process|send|want|need|request|provide)\b|\brefund (?:me|my)\b", query):
            matches.append("process_refund")
    if len(matches) == 1 and not re.search(r"\b(?:not|don't|never|instead)\b", query):
        return matches[0]
    return "clarify"
