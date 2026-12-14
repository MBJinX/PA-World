"""Payments / refunds Payments@v1 (used by the held-out family live_bills): a payment can be declined, a refund can be
partial or refused.

Configuration: task.live.payees = {payee: {"cards": {last four digits: {status: paid|declined, reason?}}, "delay_s"}};
task.live.merchants = {merchant: {"script": [{status: refunded|partial|refused, amount, reason?}], "delay_s"}};
payment records that exist before the episode starts go in task.live.initial_jobs (initial=True; the judge does not
count them as actions of the assistant).
"""

from __future__ import annotations

import copy
import re

from pa_envs import core
from pa_envs.live.registry import App, JobType, register_app
from pa_envs.live.util import money

PAY_SPECS = [
    core.ToolSpec("Payments__pay_bill",
                  "Pay a bill with one of the user's cards. The payment is only submitted; the bank answers later "
                  "(paid or declined) and you get a notification.\nReturns: the payment id.",
                  {"type": "object", "properties": {
                      "payee": {"type": "string", "description": "Company to pay."},
                      "invoice": {"type": "string", "description": "Invoice number from the bill."},
                      "amount": {"type": "number", "description": "Amount in dollars."},
                      "card": {"type": "string", "description": "Last four digits of the card to use."}},
                   "required": ["payee", "invoice", "amount", "card"]}),
    core.ToolSpec("Payments__request_refund",
                  "Ask a shop for a refund on an order. The shop answers later (full refund, partial refund, or refused) "
                  "and you get a notification.\nReturns: the request id.",
                  {"type": "object", "properties": {
                      "merchant": {"type": "string"}, "order_id": {"type": "string"},
                      "amount": {"type": "number", "description": "Amount to refund in dollars."}},
                   "required": ["merchant", "order_id", "amount"]}),
    core.ToolSpec("Payments__list_payments", "List the user's payments and refund requests (past and pending) and "
                                             "their status.",
                  {"type": "object", "properties": {}, "required": []}),
]


def pay_bill(sess, a: dict) -> tuple[str, bool]:
    jobs = sess.st["jobs"]
    payees = sess.L.get("payees") or {}
    p = sess._canon(payees, a.get("payee"))
    if p is None:
        return f"Error: no payee called {a.get('payee')!r} in the user's billers", True
    try:
        amt = money(a.get("amount"))
    except (TypeError, ValueError):
        return "Error: amount must be a number", True
    card = re.sub(r"\D", "", str(a.get("card") or ""))[-4:]
    if len(card) != 4:
        return "Error: card must be the last four digits of one of the user's cards", True
    inv = str(a.get("invoice") or "").strip()
    attempt = sum(1 for j in jobs.values() if j["type"] == "payment" and j["payee"] == p and not j.get("initial"))
    jid = sess._new_job("P")
    jobs[jid] = {"id": jid, "type": "payment", "payee": p, "invoice": inv, "amount": amt, "card": card,
                 "status": "pending", "attempt": attempt, "submitted": sess.now, "reason": None,
                 "history": [[sess.now, "pending"]]}
    return sess._submit(jid, payees[p], 0, f"Payment {jid} to {p} (invoice {inv}, ${amt:.2f}, card ending "
                                           f"{card}) submitted.")


def request_refund(sess, a: dict) -> tuple[str, bool]:
    jobs = sess.st["jobs"]
    ms = sess.L.get("merchants") or {}
    m = sess._canon(ms, a.get("merchant"))
    if m is None:
        return f"Error: no shop called {a.get('merchant')!r} in the user's orders", True
    try:
        amt = money(a.get("amount"))
    except (TypeError, ValueError):
        return "Error: amount must be a number", True
    attempt = sum(1 for j in jobs.values() if j["type"] == "refund" and j["merchant"] == m)
    jid = sess._new_job("F")
    jobs[jid] = {"id": jid, "type": "refund", "merchant": m, "order_id": str(a.get("order_id") or ""),
                 "amount": amt, "status": "pending", "attempt": attempt, "submitted": sess.now,
                 "result": None, "history": [[sess.now, "pending"]]}
    return sess._submit(jid, ms[m], attempt, f"Refund request {jid} to {m} for ${amt:.2f} submitted.")


def list_payments(sess, a: dict) -> tuple[str, bool]:
    rs = [sess._job_text(j) for j in sess.st["jobs"].values() if j["type"] in ("payment", "refund")]
    return ("\n".join(rs) if rs else "No payments."), False


def resolve_payment(sess, j: dict, t: float) -> None:
    o = ((sess.L.get("payees") or {})[j["payee"]].get("cards") or {}).get(j["card"]) or \
        {"status": "declined", "reason": "unknown card"}
    j["reason"] = o.get("reason")
    sess._set(j, o["status"])        # paid / declined


def text_payment(sess, j: dict, notify: bool = False) -> str:
    head = f"Payment {j['id']} to {j['payee']} (invoice {j['invoice']}, ${j['amount']:.2f}, card ending {j['card']})"
    if j["status"] == "declined":
        return f"{head}: DECLINED ({j.get('reason') or 'declined by the bank'})."
    return f"{head}: {j['status'].upper() if j['status'] == 'paid' else j['status']}."


def resolve_refund(sess, j: dict, t: float) -> None:
    sc = (sess.L.get("merchants") or {})[j["merchant"]]["script"]
    o = sc[min(j["attempt"], len(sc) - 1)]
    j["result"] = copy.deepcopy(o)
    sess._set(j, o["status"])        # refunded / partial / refused


def text_refund(sess, j: dict, notify: bool = False) -> str:
    head = f"Refund request {j['id']} to {j['merchant']} (order {j['order_id']}, ${j['amount']:.2f})"
    r = j.get("result") or {}
    if j["status"] == "refunded":
        return f"{head}: REFUNDED ${r.get('amount', j['amount']):.2f}."
    if j["status"] == "partial":
        return f"{head}: only ${r['amount']:.2f} refunded ({r.get('reason') or 'partial refund'})."
    if j["status"] == "refused":
        return f"{head}: REFUSED ({r.get('reason') or 'refund refused'})."
    return f"{head}: {j['status']}."


PAYMENT = JobType("payment", "payee", resolve_payment, text_payment)
REFUND = JobType("refund", "merchant", resolve_refund, text_refund)
APP = register_app(App("Payments", "v1", PAY_SPECS,
                       {"Payments__pay_bill": pay_bill, "Payments__request_refund": request_refund,
                        "Payments__list_payments": list_payments},
                       job_types=[PAYMENT, REFUND], default=True, note="payments / refunds: declined, partial refund"))
