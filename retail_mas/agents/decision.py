"""Apply retail policy and optionally record a model eligibility assessment."""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from ..src.prompts import DECISION_PROMPT
from ..src.objects import Assessment, Decision, Intent, Task
from ..src.retail_rules import evaluate


def decide(
    task: Task, intent: Intent, order: dict, product: dict, policy: dict,
    payment: dict | None, model: BaseChatModel | None,
) -> Decision:
    policy_decision = evaluate(intent, order, product, policy, payment, task.as_of)
    if model is None:
        return policy_decision

    facts = {
        "intent": intent, "as_of": task.as_of.isoformat(), "order": order,
        "product": product, "policy": policy, "payment": payment,
    }
    assessment = model.with_structured_output(Assessment).invoke([
        SystemMessage(content=DECISION_PROMPT),
        HumanMessage(content=json.dumps(facts)),
    ])
    assessment = Assessment.model_validate(assessment)
    if policy_decision.approved and not assessment.eligible:
        return Decision(
            approved=False, reason="The request could not be approved by the eligibility assessment.",
            model_assessment=assessment,
        )
    return policy_decision.model_copy(update={"model_assessment": assessment})
