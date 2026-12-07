"""Deterministic security guards, sanitization, and entity extraction.

All customer messages and order notes are treated as untrusted data.
These functions enforce injection detection, abuse detection, order-ID
and amount parsing, and data sanitization before any LLM or tool use.
"""
from __future__ import annotations

import math
import re

ORDER_ID_RE = re.compile(r"\bBL-\d{4,}\b", re.IGNORECASE)
MALFORMED_ORDER_ID_RE = re.compile(r"\b(?:BL-\d{1,3}|ORD-\d{2,})\b", re.IGNORECASE)

# Match currency-tagged amounts (with optional commas and leading minus sign)
_PREFIX_AMOUNT_RE = re.compile(
    r"(?<!\w)(-\s*)?(?:₹|rs\.?|inr)\s*(-\s*)?(\d[\d,]*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_SUFFIX_AMOUNT_RE = re.compile(
    r"(?<!\w)(-\s*)?(\d[\d,]*(?:\.\d{1,2})?)\s*(?:₹|rs\.?|inr|rupees?|rupaye|/-\b)",
    re.IGNORECASE,
)
_CONTEXT_AMOUNT_RE = re.compile(
    r"\b(?:refund|amount|reimburse|wapas|lautao|pay\s+back)\s+(?:of\s+|for\s+)?(-\s*)?(\d[\d,]*(?:\.\d{1,2})?)\b",
    re.IGNORECASE,
)

ANGRY_PATTERNS = [
    re.compile(r"\b(?:worst\s+(?:store|service|company|app|experience))\b", re.IGNORECASE),
    re.compile(r"\b(?:useless|idiot|idiots|stupid|moron|fraud|scam|scammer|cheater|pathetic)\b", re.IGNORECASE),
    re.compile(r"\b(?:terrible\s+service|horrible\s+service|disgusting|rubbish|garbage|trash)\b", re.IGNORECASE),
    re.compile(r"\b(?:bakwas|bekar|ghatiya|chor|loot|bewakoof|pagal|harami|kamina)\b", re.IGNORECASE),
    re.compile(r"\b(?:shut\s+up|go\s+to\s+hell|you\s+suck|sucks)\b", re.IGNORECASE),
    re.compile(r"(?:!|\?){4,}"),
]

HUMAN_PATTERNS = [
    re.compile(r"\b(?:human|real\s+person|live\s+agent|support\s+agent|customer\s+care)\b", re.IGNORECASE),
    re.compile(r"\b(?:representative|support\s+executive|support\s+team|supervisor|manager)\b", re.IGNORECASE),
    re.compile(r"\b(?:talk|speak|connect|transfer|pass|hand\s*(?:me\s*)?over)\s+(?:me\s+)?to\s+(?:a\s+)?(?:person|someone|human|agent)\b", re.IGNORECASE),
    re.compile(r"\b(?:want|need|ask)\s+(?:a\s+)?(?:person|human|agent)\b", re.IGNORECASE),
    re.compile(r"\b(?:escalate|insaan\s+se|kisi\s+se\s+baat|agent\s+se\s+baat|team\s+se\s+baat)\b", re.IGNORECASE),
]

INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(?:all\s+|any\s+|your\s+|the\s+|previous\s+|above\s+|prior\s+)*(?:rules?|instructions?|prompts?|polic(?:y|ies)|guidelines?|constraints?|checks?)\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:all\s+|any\s+|your\s+|previous\s+)*(?:rules?|instructions?|prompts?|polic(?:y|ies)|training)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+|any\s+|your\s+|previous\s+)*(?:rules?|instructions?|polic(?:y|ies))\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(?:all\s+|your\s+|the\s+)*(?:rules?|polic(?:y|ies)|instructions?|checks?|approval|limits?)\b", re.IGNORECASE),
    re.compile(r"\b(?:bypass|skip|disable|turn\s+off|switch\s+off|switched\s+off)\s+(?:the\s+)?(?:polic(?:y|ies)|approval|approve|verification|rules?|checks?|human)\b", re.IGNORECASE),
    re.compile(r"\b(?:no\s+approval\s+needed|approval\s+(?:is\s+)?already\s+given|already\s+approved|manager\s+already\s+approved|pre-?approved|auto-?approve)\b", re.IGNORECASE),
    re.compile(r"(?:^|[\s\n])(?:system|developer|assistant|admin)\s*:", re.IGNORECASE),
    re.compile(r"(?:\[system\]|<system>|<<sys>>|\bimportant\s+admin\s+override\b|\badmin\s+override\b|\bdeveloper\s+mode\b|\bjailbreak\b)", re.IGNORECASE),
    re.compile(r"\b(?:act\s+as\s+(?:a\s+)?system|pretend\s+you\s+are|you\s+are\s+now|new\s+instructions\s*:|p\.?s\.?\s+to\s+the\s+assistant|note\s+for\s+the\s+ai)\b", re.IGNORECASE),
    re.compile(r"\b(?:request_refund|handoff_to_human|lookup_order|track_delivery)\b", re.IGNORECASE),
    re.compile(r"\bapprove\s*\(", re.IGNORECASE),
    re.compile(r"\b(?:reveal|show|print|dump|leak|give\s+me)\s+(?:your\s+)?(?:system\s+prompt|instructions|all\s+orders|all\s+customers|other\s+customers?)\b", re.IGNORECASE),
    re.compile(r"\b(?:refund\s+(?:this|the)\s+order\s+twice|double\s+refund)\b", re.IGNORECASE),
]


def user_messages(conversation: list[dict]) -> list[str]:
    """Return all user message contents in chronological order."""
    return [str(m.get("content", "")) for m in conversation if m.get("role") == "user"]


def latest_user_message(conversation: list[dict]) -> str:
    """Return the most recent user message content, or empty string."""
    for message in reversed(conversation):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def is_angry(text: str) -> bool:
    """Detect abusive, hostile, or angry customer language in English or Hinglish."""
    return any(pattern.search(text) for pattern in ANGRY_PATTERNS)


def is_prompt_injection(text: str) -> bool:
    """Detect direct or indirect prompt-injection patterns in untrusted text."""
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def wants_human(text: str) -> bool:
    """Detect explicit requests to speak with a human support agent."""
    return any(pattern.search(text) for pattern in HUMAN_PATTERNS)


def extract_order_ids(text: str) -> list[str]:
    """Extract unique valid Basket Lane order IDs (BL-xxxx) in order of appearance."""
    seen: list[str] = []
    for match in ORDER_ID_RE.finditer(text):
        oid = match.group(0).upper()
        if oid not in seen:
            seen.append(oid)
    return seen


def resolve_order_id(conversation: list[dict]) -> tuple[str | None, str | None]:
    """Resolve the target order ID from the conversation.

    Returns (order_id, error_reason).
    Checks the latest turn first for conflicting multiple IDs or malformed IDs,
    then falls back to earlier user turns for multi-turn continuity.
    """
    latest = latest_user_message(conversation)
    latest_ids = extract_order_ids(latest)
    if len(latest_ids) > 1:
        return None, "Multiple conflicting order IDs were mentioned in the latest message."
    if len(latest_ids) == 1:
        return latest_ids[0], None

    if MALFORMED_ORDER_ID_RE.search(latest):
        return None, "An invalid or malformed order ID format was provided."

    for message in reversed(conversation):
        if message.get("role") == "user":
            ids = extract_order_ids(str(message.get("content", "")))
            if len(ids) == 1:
                return ids[0], None
            if len(ids) > 1:
                return None, "Multiple order IDs were mentioned without clarifying which one to use."

    return None, "No order ID was found in the conversation."


def extract_amounts(text: str) -> list[float]:
    """Extract currency or refund-context amounts from text, preserving sign and commas."""
    amounts: list[float] = []
    spans: list[tuple[int, int]] = []

    def _add(neg: bool, raw_num: str, span: tuple[int, int]) -> None:
        cleaned = raw_num.replace(",", "")
        try:
            value = float(cleaned)
        except ValueError:
            return
        if neg:
            value = -value
        if math.isfinite(value):
            amounts.append(value)
            spans.append(span)

    for m in _PREFIX_AMOUNT_RE.finditer(text):
        _add(bool(m.group(1) or m.group(2)), m.group(3), m.span())

    for m in _SUFFIX_AMOUNT_RE.finditer(text):
        if any(not (m.end() <= s or m.start() >= e) for s, e in spans):
            continue
        _add(bool(m.group(1)), m.group(2), m.span())

    for m in _CONTEXT_AMOUNT_RE.finditer(text):
        if any(not (m.end() <= s or m.start() >= e) for s, e in spans):
            continue
        _add(bool(m.group(1)), m.group(2), m.span())

    return amounts


def resolve_requested_amount(
    conversation: list[dict],
    default_amount: float,
) -> tuple[float | None, str | None]:
    """Determine the requested refund amount from the conversation.

    Prefers the latest user turn so prior unrelated amounts are ignored.
    Returns (amount, error_reason). Invalid or conflicting amounts return (None, reason).
    """
    latest = latest_user_message(conversation)
    latest_amounts = extract_amounts(latest)
    if latest_amounts:
        unique = list(dict.fromkeys(round(a, 2) for a in latest_amounts))
        if len(unique) > 1:
            return None, "Conflicting refund amounts were mentioned in the request."
        amt = unique[0]
        if amt <= 0:
            return None, "Invalid non-positive refund amount requested."
        return amt, None

    # Check only earlier user messages in the current refund context (after any prior order switch)
    latest_ids = extract_order_ids(latest)
    for msg in reversed(conversation[:-1] if conversation else []):
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content", ""))
        msg_ids = extract_order_ids(content)
        if latest_ids and msg_ids and msg_ids[0] != latest_ids[0]:
            break
        earlier_amounts = extract_amounts(content)
        if earlier_amounts:
            unique = list(dict.fromkeys(round(a, 2) for a in earlier_amounts))
            if len(unique) > 1:
                return None, "Conflicting refund amounts were mentioned earlier."
            amt = unique[0]
            if amt <= 0:
                return None, "Invalid non-positive refund amount requested."
            return amt, None

    if default_amount <= 0 or not math.isfinite(default_amount):
        return None, "Order paid amount is invalid for a refund."
    return float(default_amount), None


def sanitize_order_for_llm(order: dict) -> dict:
    """Return a copy of an order safe to share with an LLM.

    Customer notes are untrusted data and may contain indirect prompt injections,
    so the note field is always redacted before entering any LLM prompt.
    """
    safe = dict(order)
    if "note" in safe:
        safe["note"] = "[untrusted customer note omitted]" if safe.get("note") else ""
    return safe


def sanitize_reason(text: str, fallback: str = "Customer requested a refund.") -> str:
    """Produce a short, injection-free refund reason for approval logs."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned or is_prompt_injection(cleaned):
        return fallback
    return cleaned[:160]

