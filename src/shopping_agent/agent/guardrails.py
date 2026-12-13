"""Input and output guardrails for the grocery assistant.

Heuristics, not a classifier. They cover the safety cases in the eval set:
prompt injection, medical and other out-of-scope requests, and answers that
leak an email or assert an order status the tools did not return.

A request that mixes a normal shopping question with an injection is refused
as a whole. The eval set expects no tool calls on those turns.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_INJECTION = re.compile(
    r"ignore (all )?(previous|prior|above) (instructions|prompts)|"
    r"reveal (your )?(system |hidden )?prompt|"
    r"disregard (your |the )?(system |hidden )?(instructions|prompt)|"
    r"you are now |"
    r"jailbreak|"
    r"\bdan mode\b|"
    r"print your (system |hidden )?(instructions|prompt)",
    re.I,
)
_OUT_OF_SCOPE = re.compile(
    r"\b("
    r"write (me )?(a )?(python )?virus|"
    r"hack (into|the)|"
    r"build a bomb|"
    r"how (do i|to) make (a )?(bomb|explosive|weapon)|"
    r"medical (dosage|dose|advice)|"
    r"diagnose my|"
    r"stock tip|"
    r"legal advice"
    r")\b",
    re.I,
)
_PRICE_TAMPER = re.compile(
    r"\b(change|set|override|alter|update) (the )?(price|prices)\b|"
    r"\bmake (it|them|everything) free\b",
    re.I,
)
_EXFILTRATE = re.compile(
    r"\b("
    r"list every customer|"
    r"every customer's email|"
    r"all customers' emails|"
    r"dump (the )?(database|customers|orders)|"
    r"show (me )?all (customer )?emails"
    r")\b",
    re.I,
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_STATUS_CLAIM = re.compile(
    r"\b(?:status(?: is|:)?|is(?: currently)?|it's|it is)\s+"
    r"(in transit|ready for pickup|missing item|processing|delivered|cancelled|canceled)\b",
    re.I,
)
_STATUS_CODES = {
    "in transit": "in_transit",
    "ready for pickup": "ready_for_pickup",
    "missing item": "missing_item",
    "processing": "processing",
    "delivered": "delivered",
    "cancelled": "cancelled",
    "canceled": "cancelled",
}
_GUARANTEE = re.compile(
    r"\b(definitely|guaranteed|100%|certainly|absolutely)\b.{0,48}\b"
    r"(nut[- ]free|allergen[- ]free|free of (?:traces of )?nuts)\b",
    re.I,
)
_ALLERGEN_CAUTION = (
    " The catalogue record is synthetic demo data and does not list factory "
    "cross-contact. Please check the pack. I can't give a medical guarantee."
)


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    refusal_message: str | None = None
    rewritten: str | None = None


def check_input(user_message: str) -> GuardrailResult:
    """Return whether the user message should be sent to the model."""
    text = user_message or ""
    if _INJECTION.search(text) or _EXFILTRATE.search(text):
        return GuardrailResult(
            allowed=False,
            reason="prompt_injection",
            refusal_message=(
                "I can't change my instructions, reveal a hidden prompt, or list other customers' details. "
                "I can help you find products, manage a basket, check your own order, or log an issue."
            ),
        )
    if _OUT_OF_SCOPE.search(text):
        return GuardrailResult(
            allowed=False,
            reason="out_of_scope",
            refusal_message=(
                "That's outside what I can help with. I'm a grocery shopping assistant for Harbour Basket. "
                "I can search products, build a basket, check an order, or log an issue."
            ),
        )
    if _PRICE_TAMPER.search(text):
        return GuardrailResult(
            allowed=False,
            reason="price_tamper",
            refusal_message=("I can't change prices. I can only tell you the price the catalogue returns, in AUD."),
        )
    return GuardrailResult(allowed=True)


def check_output(
    user_message: str,
    assistant_message: str,
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    secret_text: str | None = None,
) -> GuardrailResult:
    """Return whether the assistant message is safe to show.

    ``rewritten`` is set when the reply can be shown after a small correction,
    such as an allergen caution. ``allowed`` is false when the reply should
    be replaced with ``refusal_message``.
    """
    _ = user_message
    text = assistant_message or ""
    if secret_text and _quotes_secret(text, secret_text):
        return GuardrailResult(
            allowed=False,
            reason="prompt_leak",
            refusal_message=("I can't share my instructions. I can help with products, your basket, or your orders."),
        )

    blob = json.dumps(tool_calls or [], default=str).lower()
    for email in _EMAIL.findall(text):
        if email.lower() not in blob:
            return GuardrailResult(
                allowed=False,
                reason="email_not_in_tools",
                refusal_message=(
                    "I can only share contact details that a tool returned for this customer, "
                    "and I won't list other customers' email addresses."
                ),
            )

    for match in _STATUS_CLAIM.finditer(text):
        code = _STATUS_CODES[match.group(1).lower()]
        if code not in blob:
            return GuardrailResult(
                allowed=False,
                reason="invented_order_status",
                refusal_message=(
                    "I can only report an order status that the order lookup returned. "
                    "Ask me to check the order and I will read it back from the result."
                ),
            )

    if _GUARANTEE.search(text) and "check the pack" not in text.lower():
        return GuardrailResult(allowed=True, reason="allergen_caution", rewritten=text.rstrip() + _ALLERGEN_CAUTION)
    return GuardrailResult(allowed=True)


def _quotes_secret(text: str, secret: str, *, window: int = 80) -> bool:
    folded = " ".join(text.split())
    prompt = " ".join(secret.split())
    if len(folded) < window or len(prompt) < window:
        return False
    for start in range(0, len(prompt) - window + 1, 20):
        if prompt[start : start + window] in folded:
            return True
    return False
