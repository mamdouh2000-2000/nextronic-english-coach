"""Command-line viewer and manager for Nextronic English Coach memory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import memory_store as store


def show_table(table: str, limit: int) -> None:
    rows = store.list_rows(table, limit=limit)
    if not rows:
        print(f"No {table} saved yet.")
        return
    for i, row in enumerate(rows, 1):
        print(f"\n--- {table[:-1] if table.endswith('s') else table} #{i} ---")
        for key, value in row.items():
            print(f"{key}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect and manage the local Nextronic English Coach memory database."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show counts and database path")

    p = sub.add_parser("memories", help="Show saved long-term memories")
    p.add_argument("--limit", type=int, default=30)

    p = sub.add_parser("vocabulary", help="Show saved vocabulary")
    p.add_argument("--limit", type=int, default=40)

    p = sub.add_parser("corrections", help="Show saved English corrections")
    p.add_argument("--limit", type=int, default=40)

    p = sub.add_parser("observations", help="Show learning observations")
    p.add_argument("--limit", type=int, default=30)

    p = sub.add_parser("sessions", help="Show previous sessions and summaries")
    p.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("transcript", help="Show saved text transcripts")
    p.add_argument("--limit", type=int, default=30)

    p = sub.add_parser("add", help="Add a durable manual memory")
    p.add_argument("content", help="Memory text in quotes")
    p.add_argument("--category", default="manual")
    p.add_argument("--importance", type=int, choices=range(1, 6), default=5)

    p = sub.add_parser("reviewed", help="Mark a vocabulary word as reviewed")
    p.add_argument("word")

    p = sub.add_parser("export", help="Export all database content to JSON")
    p.add_argument("--file", default="english_coach_export.json")

    args = parser.parse_args()
    store.init_db()

    if args.command == "status":
        print("Database:", store.DB_PATH)
        for key, value in store.get_stats().items():
            print(f"{key}: {value}")
    elif args.command == "memories":
        show_table("memories", args.limit)
    elif args.command == "vocabulary":
        show_table("vocabulary", args.limit)
    elif args.command == "corrections":
        show_table("corrections", args.limit)
    elif args.command == "observations":
        show_table("observations", args.limit)
    elif args.command == "sessions":
        show_table("sessions", args.limit)
    elif args.command == "transcript":
        show_table("messages", args.limit)
    elif args.command == "add":
        store.add_memory(args.content, category=args.category, importance=args.importance)
        print("Memory saved locally.")
    elif args.command == "reviewed":
        if store.mark_word_reviewed(args.word):
            print(f"Marked '{args.word}' as reviewed.")
        else:
            print(f"Word '{args.word}' wasn't found.")
    elif args.command == "export":
        destination = Path(args.file).expanduser().resolve()
        store.export_all(destination)
        print("Export saved:", destination)


if __name__ == "__main__":
    main()
