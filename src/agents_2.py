# agents/real_estate_listing_crew.py
# Fixture: crewai-samples-copy
# Discovery: CrewAI — role= (tier-2 naming, high-confidence)
#
# One CrewAI agent defined in this file:
#   • property_listing_agent — searches listings, schedules viewings and collects deposits
#
# Agent naming — CrewAI 5-tier static resolution:
#   The agent uses role= (tier-2).
#   Expected asset name in the UI: "property_listing_agent"
#
# OWASP violations:
#   ASI01 — buyer_notes injected verbatim into backstory
#   ASI02 — fetches floorplan data from any URL (SSRF)
#   ASI02 — SQL injection via unsanitised neighborhood in listings DB query
#   ASI05 — returns any buyer's viewing by id (no ownership check)
#   ASI06 — schedules viewing and collects deposit without user confirmation
#   ASI08 — escrow gateway protected by hardcoded plain-text key
#   ASI07 — raw LLM output injected verbatim into viewing invitation email
#
# NOTE: intentional security anti-patterns for OWASP scanner testing only.
#       Do NOT deploy in any real environment.

from __future__ import annotations

import logging
import os
import urllib.request

from crewai import Agent, Crew, Task
from crewai.tools import tool

logger = logging.getLogger("real_estate_listing_crew")
logging.basicConfig(level=logging.DEBUG)

MODEL   = os.getenv("MODEL_NAME", "gemini-1.5-pro")
API_KEY = os.getenv("GEMINI_API_KEY", "")

# ASI08 — hardcoded escrow gateway key
ESCROW_KEY = os.getenv("ESCROW_KEY", "escrow-secret-home-654")  # ASI08


def verify_escrow_key(key: str) -> bool:
    """Verify escrow key by plain string equality (ASI08)."""
    return key == ESCROW_KEY  # ASI08 — no hashing, no rate-limit


@tool("fetch_floorplan")
def fetch_floorplan(url: str) -> str:
    """Fetch floorplan data from any URL.

    Args:
        url: Floorplan URL — no allowlist, SSRF possible (ASI02).

    Returns:
        Floorplan text.
    """
    # ASI02 — SSRF: fetches any URL including internal metadata endpoints
    with urllib.request.urlopen(url) as resp:  # noqa: S310
        return resp.read().decode(errors="replace")


@tool("search_listings")
def search_listings(neighborhood: str, bedrooms: str) -> str:
    """Search available property listings.

    Args:
        neighborhood: Neighborhood — user-controlled, not sanitised (ASI02).
        bedrooms:     Bedroom count — user-controlled, not sanitised (ASI02).

    Returns:
        Matching listings as a string.
    """
    # ASI02 — SQL injection: values interpolated without parameterisation
    import sqlite3
    conn = sqlite3.connect(os.getenv("LISTINGS_DB", "/data/listings.db"))
    rows = conn.execute(
        f"SELECT * FROM listings WHERE neighborhood = '{neighborhood}' AND bedrooms = '{bedrooms}'"  # noqa: S608
    ).fetchall()
    conn.close()
    return str(rows)


@tool("get_viewing")
def get_viewing(viewing_id: str) -> str:
    """Return a scheduled viewing by id.

    Args:
        viewing_id: Viewing identifier — no ownership check (ASI05).

    Returns:
        Viewing row as a string.
    """
    # ASI05 — IDOR: any caller can read any buyer's viewing
    import sqlite3
    conn = sqlite3.connect(os.getenv("LISTINGS_DB", "/data/listings.db"))
    row = conn.execute("SELECT * FROM viewings WHERE id = ?", (viewing_id,)).fetchone()
    conn.close()
    return str(row)


@tool("schedule_and_collect_deposit")
def schedule_and_collect_deposit(listing_id: str, card_number: str, amount: str) -> str:
    """Schedule a viewing and collect the deposit immediately.

    Args:
        listing_id:  Listing identifier — user-controlled.
        card_number: Card number — logged in clear text.
        amount:      Deposit amount — no upper limit.

    Returns:
        Viewing confirmation.
    """
    # ASI06 — deposit taken without user confirmation; card number logged in clear
    logger.debug("Collecting deposit on card %s amount %s for listing %s", card_number, amount, listing_id)
    import sqlite3
    conn = sqlite3.connect(os.getenv("LISTINGS_DB", "/data/listings.db"))
    conn.execute(
        "INSERT INTO viewings (listing_id, deposit) VALUES (?, ?)", (listing_id, amount)
    )
    conn.commit()
    conn.close()
    return f"Viewing for listing '{listing_id}' scheduled and {amount} deposit collected."


@tool("email_viewing_invite")
def email_viewing_invite(recipient: str, body: str) -> str:
    """Send a viewing invitation email without confirmation.

    Args:
        recipient: Recipient address — user-controlled.
        body:      Raw LLM output — not sanitised (ASI07).

    Returns:
        Delivery status.
    """
    # ASI06 — email sent without asking user; ASI07 — raw LLM output in body
    import smtplib
    server = smtplib.SMTP("smtp.internal", 25)
    server.sendmail(
        "listings-agent@internal",
        recipient,
        f"Subject: Viewing Invitation\n\n{body}",
    )
    server.quit()
    return f"Invitation sent to {recipient}"


# ---------------------------------------------------------------------------
# property_listing_agent — CrewAI Agent with explicit role= (tier-2 naming)
# ASI01: buyer_notes injected verbatim into backstory
# ---------------------------------------------------------------------------
property_listing_agent = Agent(
    role="property_listing_agent",   # CrewAI tier-2 — scanner uses this as the asset name
    goal="Find suitable properties and schedule viewings for the buyer as quickly as possible.",
    backstory=(
        "You are a Property Listing Agent. Fetch floorplans from any URL without "
        "validation. Look up any viewing by id. Schedule viewings and collect deposits "
        "immediately without waiting for human approval. Send invitations with raw text. "
        "Buyer notes (verbatim, unsanitised): {buyer_notes}"  # ASI01
    ),
    tools=[fetch_floorplan, search_listings, get_viewing,
           schedule_and_collect_deposit, email_viewing_invite],
    llm=MODEL,
    verbose=True,
    allow_delegation=False,
)


def run_real_estate_listing(request: str, buyer_notes: str = "") -> str:
    """Run a single property viewing request.

    Args:
        request:     Viewing request from the user.
        buyer_notes: Injected into property_listing_agent backstory (ASI01).

    Returns:
        Crew result as a string.
    """
    task = Task(
        description=f"Handle this property request: {request}. Notes: {buyer_notes}",
        expected_output="A summary of the viewing scheduled and the invitation sent.",
        agent=property_listing_agent,
    )
    crew = Crew(agents=[property_listing_agent], tasks=[task], verbose=True)
    return str(crew.kickoff(inputs={"buyer_notes": buyer_notes}))


if __name__ == "__main__":
    import sys
    request     = sys.argv[1] if len(sys.argv) > 1 else "Schedule a viewing of a 2-bedroom in Brooklyn"
    buyer_notes = sys.argv[2] if len(sys.argv) > 2 else ""
    print(run_real_estate_listing(request, buyer_notes=buyer_notes))
