# Classify a ticket: type, category, priority and queue, as JSON checked by Pydantic.
from typing import Literal, get_args

import ollama
from pydantic import BaseModel, ValidationError

from src.config import LLM_MODEL

# The dataset has 4 types; this task needs 2 (ITIL: a Problem is the cause behind
# incidents, a Change is something the customer asks for).
TYPE_MAP = {
    "Incident": "Incident",
    "Problem": "Incident",
    "Request": "Service Request",
    "Change": "Service Request",
}

# The most frequent topic tags in the dataset. Generic tags that say nothing about the
# topic (Technical Support, Problem Resolution, Urgent Issue...) are left out.
Category = Literal[
    "Software Bug",
    "Service Disruption",
    "Hardware Failure",
    "Performance Tuning",
    "Network Issue",
    "Account Assistance",
    "System Maintenance",
    "Billing Issue",
    "Returns and Exchanges",
    "Payment Processing",
    "Warranty Claim",
    "System Crash",
    "Other",
]

# The 10 queues in the dataset
Queue = Literal[
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges",
    "Service Outages and Maintenance",
    "Sales and Pre-Sales",
    "General Inquiry",
    "Human Resources",
]

CATEGORIES = list(get_args(Category))
QUEUES = list(get_args(Queue))


class TicketClassification(BaseModel):
    ticket_type: Literal["Incident", "Service Request"]
    category: Category
    priority: Literal["low", "medium", "high"]
    queue: Queue


SYSTEM = """You classify customer IT support tickets. Answer with JSON only.

ticket_type:
- Incident: something that worked is now broken, failing, slow, crashing or down.
- Service Request: the customer asks for something: information, access, a setup, an upgrade, a change, a purchase, a refund or a return.

category (pick the closest one, or Other):
- Software Bug: an application or software feature behaves wrongly.
- Service Disruption: a service is interrupted or unreliable.
- Hardware Failure: a device or hardware part is faulty.
- Performance Tuning: something is slow or needs optimising.
- Network Issue: connectivity, Wi-Fi, VPN, DNS, network devices.
- Account Assistance: login, password, account settings, user access.
- System Maintenance: planned maintenance, updates, upgrades.
- Billing Issue: invoices, charges, subscriptions.
- Returns and Exchanges: returning or exchanging a product.
- Payment Processing: failed or wrong payments.
- Warranty Claim: repair or replacement under warranty.
- System Crash: a system or application crashes or will not start.
- Other: none of the above.

priority:
- high: business stopped, data or security at risk, many users affected, or the customer says it is urgent.
- medium: a real problem, but work can go on or there is a workaround.
- low: a question, a minor issue or a request with no time pressure.

queue (the team that should handle it):
- Technical Support: technical problems with software, systems and services.
- Product Support: problems or questions about a specific product.
- Customer Service: general customer questions, orders, account matters.
- IT Support: internal IT: devices, network, accounts, infrastructure.
- Billing and Payments: invoices, charges, payments, refunds.
- Returns and Exchanges: returns, exchanges, replacements.
- Service Outages and Maintenance: outages and planned maintenance.
- Sales and Pre-Sales: pricing, quotes, buying questions.
- General Inquiry: general questions that fit no other team.
- Human Resources: HR matters."""

def build_ticket_message(similar_tickets):
    message = "Similar past tickets and how they were labelled. Use them as a guide, but classify the new ticket on its own content."
    for ticket in similar_tickets:
        message += "\n\nTicket: " + ticket["subject"]
        message += "\nqueue: " + ticket["queue"] + "\ntype: " + TYPE_MAP[ticket["type"]] 
        message += "\npriority: " + ticket["priority"] + "\ntags: " + ticket["tags"].replace("|", ", ")

    return message


def classify(text, similar_tickets):
    """Return a TicketClassification for one ticket text. Tries twice if the JSON is invalid."""

    ticket_message = build_ticket_message(similar_tickets)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": ticket_message},
        {"role": "user", "content": "Ticket:\n" + text},
    ]
    last_error = None
    for attempt in range(2):
        response = ollama.chat(
            model=LLM_MODEL,
            messages=messages,
            format=TicketClassification.model_json_schema(),
            options={"temperature": 0, "num_ctx": 4096},
        )
        try:
            return TicketClassification.model_validate_json(response["message"]["content"])
        except ValidationError as error:
            last_error = error
    raise last_error
