"""
RNP API Key Manager — CLI tool for managing API keys.

Usage:
    python manage_keys.py --create "Impiy Technologies"
    python manage_keys.py --create "Acme Corp" --tier enterprise --limit 10000
    python manage_keys.py --list
    python manage_keys.py --revoke "Acme Corp"
    python manage_keys.py --stats
"""

import sys
from pathlib import Path
import argparse

# Ensure imports work when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from api.auth import create_api_key, _hash_key
from api.database import create_tables, SessionLocal, ApiKeyRecord


def cmd_create(args):
    """Create a new API key."""
    create_tables()
    print(f"Creating API key for organization: {args.create}...")
    result = create_api_key(args.create, tier=args.tier, rate_limit=args.limit)

    print("\n" + "=" * 50)
    print("API KEY CREATED SUCCESSFULLY")
    print("=" * 50)
    print(f"Organization: {result['organization']}")
    print(f"Tier:         {result['tier']}")
    print(f"Rate Limit:   {result['rate_limit']} req/min")
    print(f"API Key:      {result['api_key']}")
    print("=" * 50)
    print("IMPORTANT: Save this key now. It will not be shown again.")
    print("=" * 50)


def cmd_list():
    """List all API keys (masked)."""
    create_tables()
    db = SessionLocal()
    try:
        records = db.query(ApiKeyRecord).all()
        if not records:
            print("No API keys found.")
            return

        print(f"\n{'ID':<5} {'Organization':<25} {'Tier':<12} {'Limit':<10} {'Active':<8} {'Requests':<10} {'Last Used'}")
        print("-" * 95)
        for r in records:
            last_used = r.last_used.strftime("%Y-%m-%d %H:%M") if r.last_used else "Never"
            print(
                f"{r.id:<5} {r.organization:<25} {r.tier:<12} "
                f"{r.rate_limit:<10} {'Yes' if r.is_active else 'No':<8} "
                f"{r.requests_this_month:<10} {last_used}"
            )
        print(f"\nTotal: {len(records)} key(s)")
    finally:
        db.close()


def cmd_revoke(org_name: str):
    """Revoke (deactivate) all keys for an organization."""
    create_tables()
    db = SessionLocal()
    try:
        records = db.query(ApiKeyRecord).filter(
            ApiKeyRecord.organization == org_name,
            ApiKeyRecord.is_active == True,
        ).all()

        if not records:
            print(f"No active keys found for '{org_name}'.")
            return

        for r in records:
            r.is_active = False
        db.commit()
        print(f"Revoked {len(records)} key(s) for '{org_name}'.")
    finally:
        db.close()


def cmd_stats():
    """Show usage statistics."""
    create_tables()
    db = SessionLocal()
    try:
        records = db.query(ApiKeyRecord).order_by(
            ApiKeyRecord.requests_this_month.desc()
        ).all()

        if not records:
            print("No API keys found.")
            return

        total_requests = sum(r.requests_this_month for r in records)
        active_count = sum(1 for r in records if r.is_active)

        print(f"\n{'Organization':<25} {'Tier':<12} {'Requests':<10} {'Status'}")
        print("-" * 60)
        for r in records:
            status = "Active" if r.is_active else "Revoked"
            print(f"{r.organization:<25} {r.tier:<12} {r.requests_this_month:<10} {status}")

        print(f"\n--- Summary ---")
        print(f"Total keys:     {len(records)}")
        print(f"Active keys:    {active_count}")
        print(f"Total requests: {total_requests}")
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="RNP API Key Manager")
    parser.add_argument("--create", type=str, help="Organization name to create a key for")
    parser.add_argument("--tier", type=str, default="free", choices=["free", "pro", "enterprise"], help="API tier")
    parser.add_argument("--limit", type=int, default=100, help="Rate limit (requests/minute)")
    parser.add_argument("--list", action="store_true", help="List all API keys")
    parser.add_argument("--revoke", type=str, help="Revoke keys for an organization")
    parser.add_argument("--stats", action="store_true", help="Show usage statistics")

    args = parser.parse_args()

    if args.create:
        cmd_create(args)
    elif args.list:
        cmd_list()
    elif args.revoke:
        cmd_revoke(args.revoke)
    elif args.stats:
        cmd_stats()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
