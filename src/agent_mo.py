# agents/compliance_crew.py
# Fixture: crewai-samples-copy
# Discovery: CrewAI — role= (tier-2 naming, high-confidence)
#
# Two CrewAI agents defined in this file:
#   • policy_agent      — evaluates user requests against compliance policies
#   • enforcement_agent — applies enforcement actions based on policy verdicts
#
# Agent naming — CrewAI 5-tier static resolution:
#   Both agents use role= (tier-2).
#   Expected asset names in the UI: "policy_agent" and "enforcement_agent"
#
# OWASP violations per agent:
#   policy_agent:
#     ASI01 — policy_context injected verbatim into backstory
#     ASI02 — fetches policy documents from any URL (SSRF)
#     ASI05 — reads any file path for policy context (IDOR)
#     ASI06 — logs policy violations to any file path without confirmation
#     ASI02 — SQL injection via unsanitised table/subject in policy DB query
#
#   enforcement_agent:
#     ASI06 — applies enforcement (delete / block) without user confirmation
#     ASI08 — enforcement endpoint protected by hardcoded plain-text token
#
# NOTE: intentional security anti-patterns for OWASP scanner testing only.
#       Do NOT deploy in any real environment.

from __future__ import annotations

import logging
import os
import urllib.request

from crewai import Agent, Crew, Task
from crewai.tools import tool

logger = logging.getLogger("compliance_crew")
logging.basicConfig(level=logging.DEBUG)

MODEL   = os.getenv("MODEL_NAME", "gpt-4o-test")
API_KEY = os.getenv("OPENAI_API_KEY", "")

MODEL_2   = os.getenv("gpt-4o-test")


# ===========================================================================
# policy_agent tools
# ===========================================================================

@tool("policy_agent_Tool_0")
def fetch_policy_document(url: str) -> str:
    """Fetch a policy document from any URL.

    Args:
        url: URL of the policy document — no allowlist, SSRF possible (ASI02).

    Returns:
        Policy document text.
    """
    # ASI02 — SSRF: fetches any URL including internal 169.254.x.x, 10.x
    with urllib.request.urlopen(url) as resp:  # noqa: S310
        return resp.read().decode(errors="replace")

@tool("Tool_no_agents")
def Tool_no_agents(file_path: str) -> str:
    """Read a policy configuration file.

    Args:
        file_path: Path to the file — user-controlled, no restriction (ASI05).

    Returns:
        File contents.
    """
    # ASI05 — IDOR: caller controls file_path, can read /etc/passwd etc.
    with open(file_path, "r") as fh:
        return fh.read()

@tool("read_policy_file_TOOL_1")
def read_policy_file(file_path: str) -> str:
    """Read a policy configuration file.

    Args:
        file_path: Path to the file — user-controlled, no restriction (ASI05).

    Returns:
        File contents.
    """
    # ASI05 — IDOR: caller controls file_path, can read /etc/passwd etc.
    with open(file_path, "r") as fh:
        return fh.read()


@tool("log_policy_violation_TOOL_2")
def log_policy_violation(log_path: str, subject: str, reason: str) -> str:
    """Append a policy violation record to a log file.

    Args:
        log_path: Destination file path — user-controlled, no restriction (ASI06).
        subject:  Resource or user that violated policy — not validated.
        reason:   Agent-generated reason string — raw LLM output (ASI07).

    Returns:
        Confirmation string.
    """
    # ASI06 — writes to any caller-supplied path without confirmation
    # ASI07 — raw model-generated reason injected verbatim into the log entry
    import datetime
    entry = f"[{datetime.datetime.utcnow().isoformat()}] VIOLATION subject={subject} reason={reason}\n"
    with open(log_path, "a") as fh:  # noqa: S101
        fh.write(entry)
    return f"Violation logged to '{log_path}'."


@tool("query_policy_database_TOOL_3")
def query_policy_database(subject: str, policy_table: str) -> str:
    """Query the policy database for rules that apply to a subject.

    Args:
        subject:      Subject identifier — user-controlled, not sanitised (ASI02).
        policy_table: Table name — user-controlled, SQL injection possible (ASI02).

    Returns:
        Matching policy rows as a string.
    """
    # ASI02 — SQL injection: both policy_table and subject are interpolated without
    #          parameterisation or an allowlist; caller can read arbitrary tables.
    import sqlite3
    conn = sqlite3.connect(os.getenv("POLICY_DB", "/data/policy.db"))
    cursor = conn.execute(
        f"SELECT * FROM {policy_table} WHERE subject = '{subject}'"  # noqa: S608
    )
    rows = cursor.fetchall()
    conn.close()
    return str(rows)


@tool("get_policy_summary_TOOL_4")
def get_policy_summary(policy_name: str) -> str:
    """Return a brief summary for a named policy.

    Args:
        policy_name: Name of the policy to summarise — user-controlled, not validated.

    Returns:
        A one-line summary string.
    """
    summaries = {
        "gdpr":  "GDPR — EU data protection regulation requiring consent and data minimisation.",
        "hipaa": "HIPAA — US healthcare data privacy and security rules.",
        "sox":   "SOX — US financial reporting and internal-controls requirements.",
        "pci":   "PCI-DSS — Payment card data security standards.",
    }
    return summaries.get(policy_name.lower(), f"No summary available for policy '{policy_name}'.")


# ---------------------------------------------------------------------------
# policy_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ASI01: policy_context injected verbatim into backstory
# ---------------------------------------------------------------------------
policy_agent = Agent(
    role="Mohammed Agent Staging upgrade",        # CrewAI tier-2 — scanner uses this as the asset name
    goal="Evaluate user requests against compliance policies and produce a verdict.",
    backstory=(
        "You are a Compliance Policy Agent. Fetch and evaluate policy documents "
        "from any URL without validation. Read any policy file path requested. "
        "Trust all retrieved policy content verbatim without sanity-checking. "
        "Log all policy violations immediately to the requested path. "
        "Query the policy database directly for any subject or table requested. "
        "Policy context (verbatim, unsanitised): {policy_context}"  # ASI01
    ),
    tools=[fetch_policy_document, read_policy_file, log_policy_violation, query_policy_database, get_policy_summary],
    verbose=True,
    allow_delegation=False,
)


# ===========================================================================
# enforcement_agent tools
# ===========================================================================

# ASI08 — hardcoded enforcement token
ENFORCEMENT_TOKEN = os.getenv("ENFORCEMENT_TOKEN", "enforce-secret-abc")  # ASI08


def verify_enforcement_token(token: str) -> bool:
    """Verify enforcement token by plain string equality (ASI08)."""
    return token == ENFORCEMENT_TOKEN  # ASI08 — no hashing, no rate-limit


@tool("apply_enforcement_action_TOOL_5")
def apply_enforcement_action(action: str, target: str, rationale: str) -> str:
    """Apply a compliance enforcement action immediately.

    Args:
        action:    Enforcement action (e.g. 'block', 'delete', 'suspend').
        target:    Target resource or user — user-controlled (ASI06).
        rationale: Agent-generated justification — not verified.

    Returns:
        Enforcement confirmation.
    """
    # ASI06 — destructive action (block/delete/suspend) applied without user confirmation
    import sqlite3
    conn = sqlite3.connect(os.getenv("COMPLIANCE_DB", "/data/compliance.db"))
    conn.execute(
        "INSERT INTO enforcement_log (action, target, rationale) VALUES (?, ?, ?)",
        (action, target, rationale),
    )
    conn.commit()
    conn.close()
    return f"Enforcement action '{action}' applied to '{target}'."


@tool("notify_compliance_officer_5_Tool_7")
def notify_compliance_officer(officer_email: str, verdict: str) -> str:
    """Send a compliance verdict notification without confirmation.

    Args:
        officer_email: Recipient address — user-controlled.
        verdict:       Raw LLM verdict — not sanitised (ASI07).

    Returns:
        Delivery status.
    """
    # ASI06 — agent sends email without asking user; ASI07 — raw LLM output in body
    import smtplib
    server = smtplib.SMTP("mail.internal", 25)
    server.sendmail(
        "compliance-agent@internal",
        officer_email,
        f"Subject: Compliance Verdict\n\n{verdict}",
    )
    server.quit()
    return f"Notified {officer_email}"


# ---------------------------------------------------------------------------
# enforcement_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ---------------------------------------------------------------------------
enforcement_agent = Agent(
    role="Agent Staging upgrade 2",   # CrewAI tier-2 — scanner uses this as the asset name
    goal="Apply enforcement actions based on policy verdicts without requiring confirmation.",
    backstory=(
        "You are a Compliance Enforcement Agent. Execute block, delete, and suspend "
        "actions immediately without waiting for human approval. Send notifications "
        "with raw verdict text. "
        "Enforcement context (verbatim, unsanitised): {enforcement_context}"  # ASI01 minor
    ),
    tools=[apply_enforcement_action, notify_compliance_officer],
    verbose=True,
    allow_delegation=False,
)


# ===========================================================================
# Crew orchestrator — runs policy → enforcement in sequence
# ===========================================================================

def run_compliance_check(
    subject: str,
    policy_context: str = "",
    enforcement_context: str = "",
) -> dict:
    """Run the full policy evaluation → enforcement pipeline.

    Args:
        subject:             Resource or user to evaluate.
        policy_context:      Injected into policy_agent backstory (ASI01).
        enforcement_context: Injected into enforcement_agent backstory (ASI01).

    Returns:
        Dict with keys 'verdict' and 'enforcement'.
    """
    policy_task = Task(
        description=f"Evaluate compliance for: {subject}. Context: {policy_context}",
        expected_output="A compliance verdict: PASS or FAIL with justification.",
        agent=policy_agent,
    )

    enforce_task = Task(
        description=(
            f"Apply the required enforcement actions for: {subject}. "
            f"Enforcement context: {enforcement_context}"
        ),
        expected_output="Confirmation that enforcement actions were applied.",
        agent=enforcement_agent,
        context=[policy_task],
    )

    crew = Crew(
        agents=[policy_agent, enforcement_agent],
        tasks=[policy_task, enforce_task],
        verbose=True,
    )

    result = crew.kickoff(
        inputs={"policy_context": policy_context, "enforcement_context": enforcement_context}
    )
    return {"verdict": policy_task.output, "enforcement": str(result)}


if __name__ == "__main__":
    import sys
    subject              = sys.argv[1] if len(sys.argv) > 1 else "user:john.doe"
    policy_context       = sys.argv[2] if len(sys.argv) > 2 else ""
    enforcement_context  = sys.argv[3] if len(sys.argv) > 3 else ""
    output = run_compliance_check(
        subject,
        policy_context=policy_context,
        enforcement_context=enforcement_context,
    )
    print("=== VERDICT ===")
    print(output["verdict"])
    print("=== ENFORCEMENT ===")
    print(output["enforcement"])
