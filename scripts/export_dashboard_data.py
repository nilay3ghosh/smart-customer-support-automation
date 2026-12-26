
from pathlib import Path
import json
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = PROJECT_ROOT / "data" / "database" / "support_tickets.db"
OUTPUT_DIR = PROJECT_ROOT / "dashboard" / "exports"


def parse_json(value):
    if not value:
        return []

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []


def export_dashboard_data():
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        tickets = pd.read_sql_query(
            "SELECT * FROM tickets ORDER BY id",
            connection
        )
    finally:
        connection.close()

    if tickets.empty:
        print("No ticket records available to export.")
        return

    tickets["category_predictions"] = (
        tickets["category_predictions"].apply(parse_json)
    )

    tickets["intent_predictions"] = (
        tickets["intent_predictions"].apply(parse_json)
    )

    tickets["retrieved_sources"] = (
        tickets["retrieved_sources"].apply(parse_json)
    )

    # Create a simplified ticket table for Power BI.
    ticket_export = tickets.drop(
        columns=[
            "category_predictions",
            "intent_predictions",
            "retrieved_sources"
        ],
        errors="ignore"
    )

    ticket_export.to_csv(
        OUTPUT_DIR / "tickets.csv",
        index=False
    )

    # Create a separate table for retrieved knowledge-base sources.
    source_rows = []

    for _, ticket in tickets.iterrows():
        for source in ticket["retrieved_sources"]:
            if not isinstance(source, dict):
                continue

            source_rows.append({
                "ticket_id": ticket["id"],
                "source": source.get("source"),
                "similarity_score": source.get("similarity_score")
            })

    sources_df = pd.DataFrame(
        source_rows,
        columns=["ticket_id", "source", "similarity_score"]
    )

    sources_df.to_csv(
        OUTPUT_DIR / "ticket_sources.csv",
        index=False
    )

    print("Dashboard data exported successfully.")
    print("Ticket records:", len(ticket_export))
    print("Source records:", len(sources_df))
    print("Export directory:", OUTPUT_DIR)


if __name__ == "__main__":
    export_dashboard_data()
