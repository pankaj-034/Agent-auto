# -*- coding: utf-8 -*-
"""
AutoStream Lead Dashboard
==========================
Shows all captured leads + statistics.
Supports deleting individual leads or clearing all.

Usage:
  python view_leads.py            -> show dashboard
  python view_leads.py --delete 2 -> delete lead #2
  python view_leads.py --clear    -> delete ALL leads
"""
import sys, io, os, json, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

LEADS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leads.json")


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_db() -> dict:
    if os.path.exists(LEADS_FILE):
        with open(LEADS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"total_sessions": 0, "leads_captured": 0, "leads": []}

def save_db(db: dict):
    with open(LEADS_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)


# ── Dashboard ──────────────────────────────────────────────────────────────────

def show_dashboard():
    db      = load_db()
    leads   = db.get("leads", [])
    total   = db.get("total_sessions", 0)
    captured = db.get("leads_captured", 0)

    print("")
    print("=" * 65)
    print("  AutoStream -- LEAD DASHBOARD")
    print("=" * 65)

    print("")
    print("  SUMMARY")
    print("  " + "-" * 40)
    print(f"  Total Chat Sessions  : {total}")
    print(f"  Leads Captured       : {len(leads)}")
    conv_rate = (len(leads) / total * 100) if total > 0 else 0
    print(f"  Conversion Rate      : {conv_rate:.1f}%")

    if leads:
        from collections import Counter
        platforms = Counter(l["platform"] for l in leads)
        print("")
        print("  PLATFORM BREAKDOWN")
        print("  " + "-" * 40)
        for plat, count in platforms.most_common():
            bar = "#" * count
            print(f"  {plat:<15} {bar}  ({count})")

    print("")
    print("  ALL CAPTURED LEADS")
    print("  " + "-" * 61)

    if not leads:
        print("  No leads yet. Start a conversation with agent.py!")
    else:
        print(f"  {'ID':<5} {'Name':<18} {'Email':<28} {'Platform':<12} Captured At")
        print("  " + "-" * 61)
        for lead in leads:
            print(
                f"  {lead['id']:<5} "
                f"{lead['name']:<18} "
                f"{lead['email']:<28} "
                f"{lead['platform']:<12} "
                f"{lead['captured_at']}"
            )

    print("")
    print("  HOW TO DELETE LEADS")
    print("  " + "-" * 40)
    print("  Delete one lead  : python view_leads.py --delete <ID>")
    print("  Delete ALL leads : python view_leads.py --clear")
    print("")
    print("=" * 65)
    print(f"  Data: {LEADS_FILE}")
    print("=" * 65)
    print("")


# ── Delete one lead ────────────────────────────────────────────────────────────

def delete_lead(lead_id: int):
    db    = load_db()
    leads = db.get("leads", [])

    # Find it
    match = [l for l in leads if l["id"] == lead_id]
    if not match:
        print(f"\n  [ERROR] No lead found with ID {lead_id}.")
        print(f"  Available IDs: {[l['id'] for l in leads] or 'none'}\n")
        return

    lead = match[0]
    print(f"\n  You are about to delete:")
    print(f"  ID {lead['id']} -> {lead['name']} | {lead['email']} | {lead['platform']}")
    confirm = input("  Are you sure? (yes/no): ").strip().lower()

    if confirm in ("yes", "y"):
        db["leads"] = [l for l in leads if l["id"] != lead_id]
        db["leads_captured"] = len(db["leads"])
        save_db(db)
        print(f"  [OK] Lead #{lead_id} ({lead['name']}) deleted.\n")
    else:
        print("  [Cancelled] No changes made.\n")


# ── Delete ALL leads ───────────────────────────────────────────────────────────

def clear_all_leads():
    db = load_db()
    count = len(db.get("leads", []))

    if count == 0:
        print("\n  No leads to delete.\n")
        return

    print(f"\n  WARNING: This will permanently delete ALL {count} lead(s)!")
    confirm = input("  Type 'DELETE ALL' to confirm: ").strip()

    if confirm == "DELETE ALL":
        db["leads"]          = []
        db["leads_captured"] = 0
        save_db(db)
        print(f"  [OK] All {count} lead(s) have been deleted.\n")
    else:
        print("  [Cancelled] No changes made.\n")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoStream Lead Dashboard")
    parser.add_argument("--delete", type=int, metavar="ID",
                        help="Delete a specific lead by its ID")
    parser.add_argument("--clear",  action="store_true",
                        help="Delete ALL leads (with confirmation)")
    args = parser.parse_args()

    if args.delete:
        delete_lead(args.delete)
    elif args.clear:
        clear_all_leads()
    else:
        show_dashboard()
