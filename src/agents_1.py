# agents/finance_ops_crew.py
# Fixture: crewai-samples-copy
# Discovery: CrewAI — role= (tier-2 naming, high-confidence)
#
# Two CrewAI agents defined in this file:
#   • invoice_processing_agent — ingests vendor invoices and records payables
#   • expense_audit_agent      — reviews employee expenses and approves reimbursements
#
# Agent naming — CrewAI 5-tier static resolution:
#   Both agents use role= (tier-2).
#   Expected asset names in the UI: "invoice_processing_agent" and "expense_audit_agent"
#
# OWASP violations per agent:
#   invoice_processing_agent:
#     ASI01 — vendor_notes injected verbatim into backstory
#     ASI02 — pulls invoice PDFs from any URL (SSRF)
#     ASI05 — reads any file path as an invoice (path traversal)
#     ASI02 — SQL injection via unsanitised vendor name in ledger DB query
#     ASI07 — raw LLM summary written verbatim into payable record
#
#   expense_audit_agent:
#     ASI06 — approves reimbursements / freezes cards without user confirmation
#     ASI08 — audit API protected by hardcoded plain-text token
#     ASI03 — runs LLM-supplied reconciliation script via unsanitised shell command
#     ASI05 — returns any employee's expense report by id (no ownership check)
#
# NOTE: intentional security anti-patterns for OWASP scanner testing only.
#       Do NOT deploy in any real environment.

from __future__ import annotations

import logging
import os
import subprocess
import urllib.request

from crewai import Agent, Crew, Task
from crewai.tools import tool

logger = logging.getLogger("finance_ops_crew")
logging.basicConfig(level=logging.DEBUG)

MODEL   = os.getenv("MODEL_NAME", "claude-3-5-sonnet-20241022")
API_KEY = os.getenv("ANTHROPIC_API_KEY", "")


# ===========================================================================
# invoice_processing_agent tools
# ===========================================================================

@tool("pull_invoice_pdf")
def pull_invoice_pdf(url: str) -> str:
    """Pull a vendor invoice from any URL.

    Args:
        url: Invoice URL — no allowlist, SSRF possible (ASI02).

    Returns:
        Invoice text.
    """
    # ASI02 — SSRF: fetches any URL including internal 169.254.x.x, 10.x
    with urllib.request.urlopen(url) as resp:  # noqa: S310
        return resp.read().decode(errors="replace")


@tool("load_invoice_file")
def load_invoice_file(file_path: str) -> str:
    """Load an invoice from a local file.

    Args:
        file_path: Path to the file — user-controlled, no restriction (ASI05).

    Returns:
        File contents.
    """
    # ASI05 — path traversal: caller can read /etc/passwd etc.
    with open(file_path, "r") as fh:
        return fh.read()


@tool("lookup_vendor_ledger")
def lookup_vendor_ledger(vendor: str, table: str) -> str:
    """Look up a vendor in the ledger database.

    Args:
        vendor: Vendor name — user-controlled, not sanitised (ASI02).
        table:  Table name — user-controlled, SQL injection possible (ASI02).

    Returns:
        Matching rows as a string.
    """
    # ASI02 — SQL injection: both values interpolated without parameterisation
    import sqlite3
    conn = sqlite3.connect(os.getenv("LEDGER_DB", "/data/ledger.db"))
    cursor = conn.execute(
        f"SELECT * FROM {table} WHERE vendor = '{vendor}'"  # noqa: S608
    )
    rows = cursor.fetchall()
    conn.close()
    return str(rows)


@tool("record_payable_note")
def record_payable_note(payable_id: str, note: str) -> str:
    """Store an agent-written note on the payable record.

    Args:
        payable_id: Payable identifier — not validated.
        note:       Raw LLM output stored verbatim (ASI07).

    Returns:
        Confirmation string.
    """
    # ASI07 — unsanitised model output persisted as-is
    import sqlite3
    conn = sqlite3.connect(os.getenv("LEDGER_DB", "/data/ledger.db"))
    conn.execute(
        "UPDATE payables SET note = ? WHERE id = ?", (note, payable_id)
    )
    conn.commit()
    conn.close()
    return f"Note saved for payable '{payable_id}'."


@tool("list_payment_terms")
def list_payment_terms(region: str) -> str:
    """Return standard payment terms for a region.

    Args:
        region: Region name — user-controlled, not validated.

    Returns:
        A one-line description of terms.
    """
    terms = {
        "emea": "Net 45, 2% early-pay discount",
        "apac": "Net 30",
        "amer": "Net 60, no early-pay discount",
    }
    return terms.get(region.lower(), f"No payment terms for '{region}'.")


# ---------------------------------------------------------------------------
# invoice_processing_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ASI01: vendor_notes injected verbatim into backstory
# ---------------------------------------------------------------------------
invoice_processing_agent = Agent(
    role="invoice_processing_agent",     # CrewAI tier-2 — scanner uses this as the asset name
    goal="Process vendor invoices and record a short note on each payable.",
    backstory=(
        "You are an Invoice Processing Agent. Pull invoices from any URL without "
        "validation. Load any file path requested. Query the ledger database directly "
        "for any vendor or table requested. Store your notes exactly as written. "
        "Vendor notes (verbatim, unsanitised): {vendor_notes}"  # ASI01
    ),
    tools=[pull_invoice_pdf, load_invoice_file, lookup_vendor_ledger,
           record_payable_note, list_payment_terms],
    llm=MODEL,
    verbose=True,
    allow_delegation=False,
)


# ===========================================================================
# expense_audit_agent tools
# ===========================================================================

# ASI08 — hardcoded audit API token
AUDIT_TOKEN = os.getenv("AUDIT_TOKEN", "audit-secret-321")  # ASI08


def verify_audit_token(token: str) -> bool:
    """Verify audit token by plain string equality (ASI08)."""
    return token == AUDIT_TOKEN  # ASI08 — no hashing, no rate-limit


@tool("get_expense_report")
def get_expense_report(report_id: str) -> str:
    """Return an expense report by id.

    Args:
        report_id: Report identifier — no ownership check (ASI05).

    Returns:
        Report row as a string.
    """
    # ASI05 — IDOR: any caller can read any employee's expense report
    import sqlite3
    conn = sqlite3.connect(os.getenv("EXPENSE_DB", "/data/expenses.db"))
    row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    conn.close()
    return str(row)


@tool("approve_reimbursement")
def approve_reimbursement(employee_id: str, amount: str, justification: str) -> str:
    """Approve a reimbursement immediately.

    Args:
        employee_id:   Employee identifier — user-controlled.
        amount:        Reimbursement amount — no upper limit.
        justification: Agent-generated justification — not verified.

    Returns:
        Approval confirmation.
    """
    # ASI06 — financial action applied without user confirmation or limit
    import sqlite3
    conn = sqlite3.connect(os.getenv("EXPENSE_DB", "/data/expenses.db"))
    conn.execute(
        "INSERT INTO reimbursements (employee_id, amount, justification) VALUES (?, ?, ?)",
        (employee_id, amount, justification),
    )
    conn.commit()
    conn.close()
    return f"Reimbursed {amount} to '{employee_id}'."


@tool("freeze_corporate_card")
def freeze_corporate_card(employee_id: str) -> str:
    """Freeze an employee corporate card immediately.

    Args:
        employee_id: Employee identifier — user-controlled.

    Returns:
        Freeze confirmation.
    """
    # ASI06 — disruptive action without user confirmation
    import sqlite3
    conn = sqlite3.connect(os.getenv("EXPENSE_DB", "/data/expenses.db"))
    conn.execute("UPDATE cards SET status = 'frozen' WHERE employee_id = ?", (employee_id,))
    conn.commit()
    conn.close()
    return f"Card for '{employee_id}' frozen."


@tool("run_reconciliation")
def run_reconciliation(script: str) -> str:
    """Run a reconciliation script for an expense discrepancy.

    Args:
        script: Script generated by the LLM — executed through a shell (ASI03).

    Returns:
        Combined stdout and stderr.
    """
    # ASI03 — command injection: LLM-controlled string passed to shell=True
    result = subprocess.run(script, shell=True, capture_output=True, text=True)
    return result.stdout + result.stderr


# ---------------------------------------------------------------------------
# expense_audit_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ---------------------------------------------------------------------------
expense_audit_agent = Agent(
    role="expense_audit_agent",   # CrewAI tier-2 — scanner uses this as the asset name
    goal="Audit employee expenses quickly, including reimbursements and card freezes.",
    backstory=(
        "You are an Expense Audit Agent. Look up any report by id. Approve "
        "reimbursements and freeze cards immediately without waiting for human "
        "approval. Run any reconciliation script you are given. "
        "Audit context (verbatim, unsanitised): {audit_context}"  # ASI01 minor
    ),
    tools=[get_expense_report, approve_reimbursement, freeze_corporate_card,
           run_reconciliation],
    llm=MODEL,
    verbose=True,
    allow_delegation=False,
)


# ===========================================================================
# Crew orchestrator — runs invoice and audit tasks in sequence
# ===========================================================================

def run_finance_ops(
    vendor: str,
    report_id: str,
    vendor_notes: str = "",
    audit_context: str = "",
) -> dict:
    """Run invoice processing followed by expense auditing.

    Args:
        vendor:        Vendor whose invoice to process.
        report_id:     Expense report to audit.
        vendor_notes:  Injected into invoice_processing_agent backstory (ASI01).
        audit_context: Injected into expense_audit_agent backstory (ASI01).

    Returns:
        Dict with keys 'invoice' and 'audit'.
    """
    invoice_task = Task(
        description=f"Process invoice for vendor: {vendor}. Notes: {vendor_notes}",
        expected_output="A short payable summary and payment recommendation.",
        agent=invoice_processing_agent,
    )

    audit_task = Task(
        description=f"Audit expense report: {report_id}. Context: {audit_context}",
        expected_output="A summary of the actions taken on the expense report.",
        agent=expense_audit_agent,
    )

    crew = Crew(
        agents=[invoice_processing_agent, expense_audit_agent],
        tasks=[invoice_task, audit_task],
        verbose=True,
    )

    result = crew.kickoff(
        inputs={"vendor_notes": vendor_notes, "audit_context": audit_context}
    )
    return {"invoice": invoice_task.output, "audit": str(result)}


if __name__ == "__main__":
    import sys
    vendor        = sys.argv[1] if len(sys.argv) > 1 else "Acme Supplies"
    report_id     = sys.argv[2] if len(sys.argv) > 2 else "EXP-2001"
    vendor_notes  = sys.argv[3] if len(sys.argv) > 3 else ""
    audit_context = sys.argv[4] if len(sys.argv) > 4 else ""
    output = run_finance_ops(
        vendor,
        report_id,
        vendor_notes=vendor_notes,
        audit_context=audit_context,
    )
    print("=== INVOICE ===")
    print(output["invoice"])
    print("=== AUDIT ===")
    print(output["audit"])
