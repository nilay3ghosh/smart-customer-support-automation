
import json

from app.database.connection import get_connection, initialize_database
from app.ml.predict import predict_ticket
from app.llm.generator import generate_response


# --------------------------------------------------
# 1. CREATE SUPPORT TICKET
# --------------------------------------------------

def create_ticket(customer_message):

    if not isinstance(customer_message, str) or not customer_message.strip():
        raise ValueError("Customer message cannot be empty.")

    customer_message = customer_message.strip()

    # ML classification
    prediction = predict_ticket(customer_message)

    # RAG + LLM response generation
    generation = generate_response(customer_message)

    sources = generation.get("sources", [])

    with get_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO tickets (
                customer_message,
                predicted_category,
                predicted_intent,
                category_predictions,
                intent_predictions,
                generated_response,
                generation_status,
                retrieved_sources,
                review_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')
        """, (
            customer_message,
            prediction["predicted_category"],
            prediction["predicted_intent"],
            json.dumps(prediction["category_top3"]),
            json.dumps(prediction["intent_top3"]),
            generation["response"],
            generation["status"],
            json.dumps(sources)
        ))

        connection.commit()
        ticket_id = cursor.lastrowid

    return get_ticket(ticket_id)


# --------------------------------------------------
# 2. GET ONE TICKET
# --------------------------------------------------

def get_ticket(ticket_id):

    with get_connection() as connection:

        row = connection.execute(
            "SELECT * FROM tickets WHERE id = ?",
            (ticket_id,)
        ).fetchone()

    if row is None:
        return None

    ticket = dict(row)

    for field in [
        "category_predictions",
        "intent_predictions",
        "retrieved_sources"
    ]:
        ticket[field] = json.loads(ticket[field] or "[]")

    return ticket


# --------------------------------------------------
# 3. LIST ALL TICKETS
# --------------------------------------------------

def list_tickets():

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                id,
                customer_message,
                predicted_category,
                predicted_intent,
                generation_status,
                review_status,
                created_at
            FROM tickets
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------
# 4. HUMAN REVIEW
# --------------------------------------------------

def review_ticket(
    ticket_id,
    decision,
    approved_response=None,
    reviewer_notes=None
):

    decision = decision.strip().lower()

    if decision not in ["approved", "rejected"]:
        raise ValueError("Decision must be approved or rejected.")

    ticket = get_ticket(ticket_id)

    if ticket is None:
        raise ValueError("Ticket not found.")

    if ticket["review_status"] != "pending":
        raise ValueError("This ticket has already been reviewed.")

    if decision == "approved":

        final_response = (
            approved_response.strip()
            if isinstance(approved_response, str) and approved_response.strip()
            else ticket["generated_response"]
        )

        if not final_response:
            raise ValueError("Cannot approve an empty response.")

    else:
        final_response = None

    with get_connection() as connection:

        connection.execute("""
            UPDATE tickets
            SET
                review_status = ?,
                approved_response = ?,
                reviewer_notes = ?,
                reviewed_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (
            decision,
            final_response,
            reviewer_notes,
            ticket_id
        ))

        connection.commit()

    return get_ticket(ticket_id)


# --------------------------------------------------
# 5. INITIALIZE DATABASE AND TEST
# --------------------------------------------------

if __name__ == "__main__":

    initialize_database()

    print("\n========== CUSTOMER SUPPORT TICKET SYSTEM ==========")

    while True:

        message = input("\nEnter customer message (or type 'exit'): ")

        if message.strip().lower() == "exit":
            break

        try:
            ticket = create_ticket(message)

            print("\nTicket created:", ticket["id"])
            print("Category:", ticket["predicted_category"])
            print("Intent:", ticket["predicted_intent"])
            print("Generation status:", ticket["generation_status"])
            print("Review status:", ticket["review_status"])

            print("\nGenerated response:")
            print(ticket["generated_response"])

            print("\nRetrieved sources:")
            for source in ticket["retrieved_sources"]:
                print(source["source"])

        except Exception as error:
            print("Ticket creation failed:", error)
