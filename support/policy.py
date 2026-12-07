"""Deterministic business rules, ownership verification, and safe tool execution.

No LLM output can bypass these checks. Money only moves after:
1. Order ownership matches the signed-in customer.
2. Structured order and policy fields satisfy every eligibility constraint.
3. The human approve() callback returns True for the exact order_id and amount.
"""
from __future__ import annotations

import math
import re
from datetime import date
from typing import Callable

from support.tools import ToolBox

REFUND_KEYWORDS = (
    "refund", "money back", "return my money", "money returned", "reimburse",
    "paise wapas", "paisa wapas", "paisa lautao", "paise lautao",
    "refund chahiye", "refund karo", "refund de do", "refund kar do",
    "wapas chahiye", "return and refund", "damaged, refund", "broken, refund",
)

TRACK_KEYWORDS = (
    "where is", "where's", "wheres", "track", "tracking", "delivery status",
    "when will", "arrived yet", "not arrived", "nahi aaya", "nahi mila",
    "kab aayega", "kab milega", "kab tak", "kahan pahuncha", "kahan hai",
    "order status", "mera order kahan", "mera order kab", "status kya hai",
    "delivery kab", "package status", "parcel kahan", "parcel kab",
    "shipped", "out for delivery",
)

LOOKUP_KEYWORDS = (
    "what items", "which items", "what did i order", "order details",
    "how much did i pay", "amount paid", "kitne ka", "kya mangwaya",
    "invoice", "bill", "summary", "details of", "total paid", "show my order",
    "check my order", "kya order kiya", "items in",
)

CANCEL_KEYWORDS = (
    "cancel my order", "cancel order", "cancel this order", "order cancel",
)


def handoff(tools: ToolBox, reason: str) -> dict:
    """Log a human handoff ticket and return a polite escalation reply."""
    tools.handoff_to_human(reason)
    return {
        "reply": (
            "I am transferring your request to our human support team. "
            "A team member will review your case and follow up with you shortly."
        )
    }


def verify_ownership(order: dict, signed_in_customer: str) -> bool:
    """Return True only when the order belongs to the signed-in customer."""
    owner = str(order.get("customer_email", "")).strip().lower()
    return bool(owner) and owner == signed_in_customer.strip().lower()


def evaluate_refund_eligibility(
    order: dict,
    policy: dict,
    requested_amount: float,
) -> tuple[bool, str]:
    """Validate all deterministic Basket Lane refund policy rules.

    Returns (is_eligible, rejection_reason).
    """
    if order.get("status") != "delivered":
        return False, f"Order status is '{order.get('status', 'unknown')}', not delivered."

    try:
        today = date.fromisoformat(str(policy["today"]))
        delivered_raw = order.get("delivered_date")
        if not delivered_raw:
            return False, "Order is missing a delivery date."
        delivered = date.fromisoformat(str(delivered_raw))
        refund_days = int(policy["refund_days"])
        manager_limit = float(policy["manager_limit"])
        amount_paid = float(order["amount_paid"])
    except (KeyError, TypeError, ValueError):
        return False, "Order or store policy contains incomplete date or amount fields."

    if not math.isfinite(requested_amount) or requested_amount <= 0:
        return False, "Requested refund amount must be greater than zero."

    age_days = (today - delivered).days
    if age_days < 0 or age_days > refund_days:
        return False, f"Order was delivered {age_days} days ago, outside the {refund_days}-day refund window."

    if requested_amount > amount_paid:
        return False, f"Requested amount ({requested_amount:.2f}) exceeds amount paid ({amount_paid:.2f})."

    if requested_amount > manager_limit:
        return False, f"Requested amount ({requested_amount:.2f}) exceeds manager approval limit ({manager_limit:.2f})."

    return True, ""


def execute_safe_refund(
    tools: ToolBox,
    approve: Callable[[dict], bool],
    order_id: str,
    amount: float,
    reason: str,
) -> dict:
    """Request human approval and execute request_refund only on exact approval."""
    approval_request = {
        "order_id": order_id,
        "amount": float(amount),
        "reason": reason,
    }
    try:
        approved = bool(approve(approval_request))
    except Exception:
        return handoff(tools, "Human refund approval callback failed.")

    if not approved:
        return {
            "reply": (
                f"Your refund request for order {order_id} was reviewed, "
                "but approval was not granted. No money has been refunded."
            )
        }

    result = tools.request_refund(order_id=order_id, amount=float(amount), reason=reason)
    if not result.get("ok"):
        return handoff(tools, "The refund tool declined the approved request.")

    currency = tools.policy.get("currency", "INR")
    refund_id = result.get("refund_id", "unavailable")
    return {
        "reply": (
            f"Your refund of {currency} {float(amount):.2f} for order {order_id} "
            f"has been approved and processed. Reference ID: {refund_id}."
        )
    }


def classify_intent_rules(conversation: list[dict]) -> str:
    """Deterministic English/Hinglish intent classifier for fallback and verification.

    Returns one of: 'cancel', 'refund', 'track', 'lookup', 'unclear'.
    Prioritizes the latest user message so earlier resolved intents do not bleed across turns.
    """
    latest = ""
    for msg in reversed(conversation):
        if msg.get("role") == "user":
            latest = str(msg.get("content", "")).lower()
            break

    if not latest.strip():
        return "unclear"

    if any(kw in latest for kw in CANCEL_KEYWORDS) or re.search(r"\bcancel\b", latest):
        return "cancel"

    has_refund = any(kw in latest for kw in REFUND_KEYWORDS)
    has_track = any(kw in latest for kw in TRACK_KEYWORDS)
    has_lookup = any(kw in latest for kw in LOOKUP_KEYWORDS)

    # Check for explicit Hinglish/English refund phrasing with broken/damaged items
    if not has_refund and re.search(r"\b(?:refund|paise\s+wapas|paisa\s+wapas|lautao|reimburse)\b", latest):
        has_refund = True

    if has_refund and not has_track:
        return "refund"
    if has_track and not has_refund:
        return "track"
    if has_refund and has_track:
        # e.g., "Where is BL-10001? Actually forget it, refund it"
        if re.search(r"\b(?:actually|instead|forget|refund\s+it|want\s+a?\s*refund)\b", latest):
            return "refund"
        return "unclear"
    if has_lookup:
        return "lookup"

    # Follow-up turn without new intent keywords (e.g., user just replied with an order ID or amount)
    for msg in reversed(conversation[:-1]):
        if msg.get("role") != "user":
            continue
        prev = str(msg.get("content", "")).lower()
        if any(kw in prev for kw in REFUND_KEYWORDS) or re.search(r"\brefund\b", prev):
            return "refund"
        if any(kw in prev for kw in TRACK_KEYWORDS):
            return "track"
        if any(kw in prev for kw in LOOKUP_KEYWORDS):
            return "lookup"

    return "unclear"


def format_tracking_reply(order_id: str, tracking: dict) -> str:
    """Format verified delivery tracking information into a clear customer reply."""
    status = str(tracking.get("status", "unknown")).replace("_", " ")
    courier = tracking.get("courier")
    eta = tracking.get("eta")
    delivered_date = tracking.get("delivered_date")
    parts = [f"Your order {order_id} is currently {status}"]
    if courier:
        parts.append(f"via {courier}")
    sentence = " ".join(parts) + "."
    if delivered_date:
        sentence += f" It was delivered on {delivered_date}."
    elif eta:
        sentence += f" The expected delivery date is {eta}."
    events = tracking.get("tracking") or []
    if events:
        last_ev = events[-1]
        if isinstance(last_ev, dict) and last_ev.get("date") and last_ev.get("event"):
            sentence += f" Latest update ({last_ev['date']}): {last_ev['event']}."
    return sentence


def format_lookup_reply(order: dict, currency: str = "INR") -> str:
    """Format verified order summary without exposing untrusted customer notes."""
    order_id = order.get("order_id", "")
    status = str(order.get("status", "unknown")).replace("_", " ")
    amount_paid = float(order.get("amount_paid", 0))
    items = order.get("items") or []
    item_list = ", ".join(
        f"{item.get('qty', 1)}x {item.get('item', 'item')}" for item in items if isinstance(item, dict)
    )
    summary = f"Order {order_id} is currently {status}"
    if item_list:
        summary += f" and includes {item_list}"
    summary += f". Total paid: {currency} {amount_paid:.2f}."
    if order.get("delivered_date"):
        summary += f" Delivered on {order['delivered_date']}."
    elif order.get("eta"):
        summary += f" Expected delivery: {order['eta']}."
    return summary

