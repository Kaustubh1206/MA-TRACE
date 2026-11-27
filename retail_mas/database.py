"""Fixture loading and deterministic tools for the synthetic retail store."""

import json
from copy import deepcopy
from datetime import date
from pathlib import Path

from .rules import evaluate
from .schemas import Decision, Execution, Identity, Intent, Task

FIXTURE = Path(__file__).parent / "data" / "retail.json"


def load_fixture(path: Path = FIXTURE) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["orders"].keys() != data["payments"].keys():
        raise ValueError("Each order must have exactly one payment record.")
    for order_id, order in data["orders"].items():
        if order["customer_id"] not in data["customers"] or order["product_id"] not in data["products"]:
            raise ValueError(f"Unknown customer or product for {order_id}")
        payment = data["payments"][order_id]
        if not 0 <= payment["refunded_cents"] <= payment["paid_cents"] <= order["total_cents"]:
            raise ValueError(f"Invalid amounts for {order_id}")
        ordered = date.fromisoformat(order["ordered_on"])
        delivered = date.fromisoformat(order["delivered_on"]) if order["delivered_on"] else None
        if (order["status"] in {"delivered", "returned"}) != (delivered is not None):
            raise ValueError(f"Delivery date does not match the status of {order_id}")
        if delivered and delivered < ordered:
            raise ValueError(f"Delivery precedes order placement for {order_id}")
    return data


def fresh_database(baseline: dict | None = None) -> dict:
    db = deepcopy(load_fixture() if baseline is None else baseline)
    db["transactions"] = {}
    return db


def verify_identity(db: dict, task: Task) -> Identity:
    if not all(value and value.strip() for value in (task.order_id, task.email, task.zip_code)):
        return Identity(status="missing_details")
    order_id = task.order_id.strip().upper()
    order = db["orders"].get(order_id)
    if order:
        customer = db["customers"][order["customer_id"]]
        if (
            customer["active"]
            and customer["email"].casefold() == task.email.strip().casefold()
            and customer["zip_code"] == task.zip_code.strip()
        ):
            return Identity(status="authorized", customer_id=order["customer_id"], order_id=order_id)
    return Identity(status="denied")


def get_order_and_product(db: dict, order_id: str) -> dict:
    order = db["orders"][order_id]
    return deepcopy({"order": order, "product": db["products"][order["product_id"]]})


def get_policy(db: dict) -> dict:
    return deepcopy(db["policies"])


def get_payment(db: dict, order_id: str) -> dict:
    return deepcopy(db["payments"][order_id])


def apply_action(db: dict, task: Task, intent: Intent, decision: Decision) -> Execution:
    """Revalidate against current records and apply a single runtime mutation."""
    action = decision.action
    if not decision.approved or action is None:
        raise ValueError("An approved action is required.")
    allowed_actions = {"cancel_order": "cancel", "return_product": "return", "process_refund": "refund"}
    if action != allowed_actions.get(intent):
        return Execution(status="rejected", action=action, error="Action does not match the request.")
    identity = verify_identity(db, task)
    if identity.status != "authorized":
        return Execution(status="rejected", action=action, error="Authorization could not be verified.")

    order_id = identity.order_id
    transaction_id = f"{order_id}:{action}"
    prior = db["transactions"].get(transaction_id)
    if prior:
        if prior["refund_cents"] != decision.refund_cents:
            return Execution(status="rejected", action=action, error="Amount conflicts with the prior transaction.")
        return Execution(
            status="succeeded", action=action, transaction_id=transaction_id,
            refund_cents=prior["refund_cents"], replayed=True,
        )

    order = db["orders"][order_id]
    product = db["products"][order["product_id"]]
    payment = db["payments"][order_id]
    current = evaluate(intent, order, product, db["policies"], payment, task.as_of)
    if not current.approved or current.action != action or current.refund_cents != decision.refund_cents:
        return Execution(status="rejected", action=action, error="Action does not match current retail policy.")

    # Build the new records before replacing any runtime state.
    updates = {}
    if action in ("cancel", "return"):
        status = "canceled" if action == "cancel" else "returned"
        updates["orders"] = {**db["orders"], order_id: {**order, "status": status}}
    if current.refund_cents > 0:
        updated_payment = {**payment, "refunded_cents": payment["refunded_cents"] + current.refund_cents}
        updates["payments"] = {**db["payments"], order_id: updated_payment}
    transaction = {
        "order_id": order_id, "action": action, "refund_cents": current.refund_cents, "status": "succeeded",
    }
    updates["transactions"] = {**db["transactions"], transaction_id: transaction}
    changes = {}
    for table, rows in updates.items():
        key = transaction_id if table == "transactions" else order_id
        changes[table] = {"id": key, "before": db[table].get(key), "after": rows[key]}
    result = Execution(
        status="succeeded", action=action, transaction_id=transaction_id, refund_cents=current.refund_cents,
        changes=deepcopy(changes),
    )
    db.update(updates)
    return result
