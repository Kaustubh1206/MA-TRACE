"""Deterministic retail lookups and runtime mutations."""

from copy import deepcopy

from .objects import Decision, Execution, Identity, Intent, Task
from .retail_rules import ACTION_BY_INTENT, POLICY_BY_INTENT, evaluate, requested_action, transaction_details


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


def get_order_and_product(db: dict, order_id: str, customer_id: str | None = None) -> dict:
    order = db["orders"][order_id]
    if customer_id is not None and order["customer_id"] != customer_id:
        raise ValueError("Order is unavailable for this customer.")
    return deepcopy({"order": order, "product": db["products"][order["product_id"]]})


def get_policy(db: dict, topic: str | None = None) -> dict:
    policy = db["policies"]
    if topic is None:
        return deepcopy(policy)
    selected = {"version": policy["version"], "topic": topic}
    if policy.get("confirmation_required", {}).get(topic):
        selected["confirmation_required"] = True
    if topic == "returns":
        keys = ("return_window_days", "non_returnable_categories")
    elif topic == "cancellations":
        keys = ("cancellable_status",)
    elif topic == "refunds":
        return {
            **selected,
            "refund_requires_return": policy.get("refund_requires_return", True),
        }
    else:
        return {"version": policy["version"], "topic": "unsupported"}
    return {**selected, **deepcopy({key: policy[key] for key in keys})}


def get_payment(db: dict, order_id: str, customer_id: str | None = None) -> dict:
    if customer_id is not None and db["orders"][order_id]["customer_id"] != customer_id:
        raise ValueError("Payment is unavailable for this customer.")
    return deepcopy(db["payments"][order_id])


def apply_action(db: dict, task: Task, intent: Intent, decision: Decision, confirmation=None) -> Execution:
    """Revalidate against current records and apply a single runtime mutation."""
    action = decision.action
    if not decision.approved or action is None:
        raise ValueError("An approved action is required.")
    if action != ACTION_BY_INTENT.get(intent) or action != requested_action(task.query, task.order_id):
        return Execution(status="rejected", action=action, error="Action does not match the request.")
    identity = verify_identity(db, task)
    if identity.status != "authorized":
        return Execution(status="rejected", action=action, error="Authorization could not be verified.")

    order_id = identity.order_id
    if db["policies"].get("confirmation_required", {}).get(POLICY_BY_INTENT[intent]):
        if confirmation != transaction_details(order_id, decision):
            return Execution(status="rejected", action=action, error="Transaction confirmation is required.")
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
