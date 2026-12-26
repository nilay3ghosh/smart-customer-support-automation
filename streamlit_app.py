
import sys
import streamlit as st
import sqlite3
import json
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

#API_URL = "http://127.0.0.1:8000/api/tickets"

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "data" / "database" / "support_tickets.db"
# Ensure project root is available for package imports.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database.connection import initialize_database
from app.services.ticket_service import (
    create_ticket,
    get_ticket,
    list_tickets,
    review_ticket
)

# Initialize SQLite database.
initialize_database()

def load_analytics_data():
    if not DATABASE_PATH.exists():
        return pd.DataFrame(), pd.DataFrame()

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        tickets = pd.read_sql_query(
            "SELECT * FROM tickets ORDER BY created_at DESC",
            connection
        )
    finally:
        connection.close()

    if tickets.empty:
        return tickets, pd.DataFrame()

    source_rows = []

    for _, ticket in tickets.iterrows():
        raw_sources = ticket.get("retrieved_sources")

        try:
            sources = json.loads(raw_sources) if raw_sources else []
        except (json.JSONDecodeError, TypeError):
            sources = []

        for source in sources:
            if isinstance(source, dict):
                source_rows.append({
                    "ticket_id": ticket["id"],
                    "source": source.get("source", "Unknown"),
                    "similarity_score": source.get("similarity_score")
                })

    sources_df = pd.DataFrame(
        source_rows,
        columns=["ticket_id", "source", "similarity_score"]
    )

    return tickets, sources_df


def show_analytics_dashboard():

    st.title("Customer Support Analytics")
    st.caption(
        "Monitor ticket volume, ML predictions, response reviews "
        "and knowledge-base usage."
    )

    if st.button("Refresh Analytics", key="refresh_analytics"):
        st.rerun()

    tickets, sources = load_analytics_data()

    if tickets.empty:
        st.info(
            "No tickets available yet. Submit customer tickets "
            "to populate the analytics dashboard."
        )
        return

    # Prepare data.
    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"], errors="coerce"
    )

    tickets["review_status"] = (
        tickets["review_status"].fillna("unknown").str.lower()
    )

    # KPI calculations.
    total = len(tickets)
    pending = (tickets["review_status"] == "pending").sum()
    approved = (tickets["review_status"] == "approved").sum()
    rejected = (tickets["review_status"] == "rejected").sum()

    st.subheader("Key Performance Indicators")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Tickets", total)
    col2.metric("Pending", int(pending))
    col3.metric("Approved", int(approved))
    col4.metric("Rejected", int(rejected))

    st.divider()

    # Category and intent charts.
    st.subheader("Ticket Classification")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Tickets by Category**")

        category_counts = (
            tickets["predicted_category"]
            .fillna("Unknown")
            .value_counts()
        )

        st.bar_chart(category_counts)

    with col2:
        st.markdown("**Tickets by Intent**")

        intent_counts = (
            tickets["predicted_intent"]
            .fillna("Unknown")
            .value_counts()
        )

        st.bar_chart(intent_counts)

    st.divider()

    # Review status.
    st.subheader("Human Review Analytics")

    status_counts = tickets["review_status"].value_counts()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Review Status Distribution**")
        st.bar_chart(status_counts)

    with col2:
        st.markdown("**Daily Ticket Volume**")

        daily_counts = (
            tickets.dropna(subset=["created_at"])
            .assign(date=lambda df: df["created_at"].dt.date)
            .groupby("date")
            .size()
        )

        if not daily_counts.empty:
            st.line_chart(daily_counts)
        else:
            st.info("No valid ticket dates available.")

    st.divider()

    # Knowledge-base source usage.
    st.subheader("Knowledge Base Analytics")

    if not sources.empty:
        source_counts = sources["source"].value_counts()

        st.markdown("**Most Frequently Retrieved Sources**")
        st.bar_chart(source_counts)

        st.markdown("**Retrieved Source Records**")
        st.dataframe(sources, use_container_width=True)
    else:
        st.info("No retrieved source records are available.")

    st.divider()

    # Ticket details.
    st.subheader("Ticket Records")

    display_columns = [
        "id",
        "predicted_category",
        "predicted_intent",
        "generation_status",
        "review_status",
        "created_at"
    ]

    available_columns = [
        column for column in display_columns
        if column in tickets.columns
    ]

    st.dataframe(
        tickets[available_columns],
        use_container_width=True,
        hide_index=True
    )

    # CSV download.
    csv_data = tickets.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Ticket Analytics CSV",
        data=csv_data,
        file_name="customer_support_analytics.csv",
        mime="text/csv"
    )

st.set_page_config(
    page_title="Smart Customer Support",
    page_icon="🎧",
    layout="wide"
)


# --------------------------------------------------
# 2. API HELPER
# --------------------------------------------------

# --------------------------------------------------
# 2. LOCAL SERVICE HELPER
# --------------------------------------------------

def api_request(method, endpoint="", **kwargs):

    method = method.upper()
    data = kwargs.get("json") or {}

    try:

        # Create ticket.
        if method == "POST" and endpoint == "/":
            return create_ticket(
                data.get("customer_message", "")
            )

        # List tickets.
        if method == "GET" and endpoint == "/":
            return list_tickets()

        # Retrieve one ticket.
        if method == "GET" and endpoint.startswith("/"):
            ticket_id = int(endpoint.strip("/"))
            return get_ticket(ticket_id)

        # Review ticket.
        if method == "POST" and endpoint.endswith("/review"):

            ticket_id = int(
                endpoint.strip("/").split("/")[0]
            )

            return review_ticket(
                ticket_id=ticket_id,
                decision=data.get("decision"),
                approved_response=data.get(
                    "approved_response"
                ),
                reviewer_notes=data.get(
                    "reviewer_notes"
                )
            )

        st.error("Unsupported service operation.")
        return None

    except ValueError as error:
        st.error(str(error))
        return None

    except Exception as error:
        st.error(f"Service error: {error}")
        return None

# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.title("🎧 AI-Powered Smart Customer Support")
st.caption(
    "ML ticket classification | RAG retrieval | "
    "LLM response generation | Human approval"
)

st.divider()


# --------------------------------------------------
# 4. NAVIGATION
# --------------------------------------------------

tab1, tab2, tab3,tab4 = st.tabs([
    "➕ New Ticket",
    "📋 All Tickets",
    "✅ Human Review",
    " 📊 Analytics"
])


# --------------------------------------------------
# 5. NEW TICKET
# --------------------------------------------------

with tab1:

    st.subheader("Submit Customer Ticket")

    customer_message = st.text_area(
        "Customer message",
        placeholder="Describe your issue here...",
        height=150,
        key="customer_message"
    )

    if st.button("Process Ticket", type="primary"):

        if not customer_message.strip():
            st.warning("Please enter a customer message.")

        else:

            with st.spinner(
                "Classifying ticket and generating response..."
            ):

                result = api_request(
                    "POST",
                    "/",
                    json={"customer_message": customer_message}
                )

            if result:

                st.session_state["last_ticket"] = result

                st.success(
                    f"Ticket #{result['id']} created successfully."
                )

    result = st.session_state.get("last_ticket")

    if result:

        st.divider()
        st.subheader(f"Ticket #{result['id']} Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Category",
            result["predicted_category"]
        )

        col2.metric(
            "Predicted Intent",
            result["predicted_intent"]
        )

        col3.metric(
            "Review Status",
            result["review_status"].upper()
        )

        st.markdown("**AI-generated response**")

        if result["generation_status"] == "generated":
            st.info(result["generated_response"])
        else:
            st.warning(result["generated_response"])

        st.markdown("**Retrieved sources**")

        for source in result.get("retrieved_sources", []):
            st.write(
                f"- {source.get('label', '')} "
                f"{source.get('source', '')}"
            )

        st.caption(
            "AI responses are drafts. A human must review them "
            "before approval."
        )


# --------------------------------------------------
# 6. ALL TICKETS
# --------------------------------------------------

with tab2:

    st.subheader("Customer Support Tickets")

    if st.button("Refresh Tickets"):

        tickets = api_request("GET", "/")

        if tickets is not None:
            st.session_state["tickets"] = tickets

    tickets = st.session_state.get("tickets")

    if tickets is None:
        tickets = api_request("GET", "/")

    if tickets:

        st.dataframe(
            tickets,
            use_container_width=True,
            hide_index=True
        )

    elif tickets == []:
        st.info("No tickets have been submitted yet.")


# --------------------------------------------------
# 7. HUMAN REVIEW
# --------------------------------------------------

with tab3:

    st.subheader("Human Review and Approval")

    pending_tickets = api_request("GET", "/")

    if pending_tickets is not None:

        pending_tickets = [
            ticket for ticket in pending_tickets
            if ticket["review_status"] == "pending"
        ]

        if not pending_tickets:

            st.success("There are no pending tickets.")

        else:

            ticket_options = {
                (
                    f"Ticket #{ticket['id']} - "
                    f"{ticket['predicted_category']} - "
                    f"{ticket['customer_message'][:55]}"
                ): ticket["id"]
                for ticket in pending_tickets
            }

            selected_label = st.selectbox(
                "Select ticket",
                list(ticket_options.keys())
            )

            selected_id = ticket_options[selected_label]

            ticket = api_request(
                "GET",
                f"/{selected_id}"
            )

            if ticket:

                st.markdown("**Customer message**")
                st.write(ticket["customer_message"])

                col1, col2 = st.columns(2)

                col1.metric(
                    "Category",
                    ticket["predicted_category"]
                )

                col2.metric(
                    "Intent",
                    ticket["predicted_intent"]
                )

                st.markdown("**Generated response**")

                generated_response = ticket.get(
                    "generated_response"
                ) or ""

                edited_response = st.text_area(
                    "Edit response before approval",
                    value=generated_response,
                    height=220,
                    key=f"response_{selected_id}"
                )

                reviewer_notes = st.text_area(
                    "Reviewer notes",
                    key=f"notes_{selected_id}"
                )

                col1, col2 = st.columns(2)

                with col1:

                    if st.button(
                        "Approve Response",
                        type="primary",
                        use_container_width=True
                    ):

                        if not edited_response.strip():
                            st.error("Response cannot be empty.")

                        else:

                            result = api_request(
                                "POST",
                                f"/{selected_id}/review",
                                json={
                                    "decision": "approved",
                                    "approved_response": edited_response,
                                    "reviewer_notes": reviewer_notes
                                }
                            )

                            if result:
                                st.success(
                                    f"Ticket #{selected_id} approved."
                                )
                                st.rerun()

                with col2:

                    if st.button(
                        "Reject Response",
                        use_container_width=True
                    ):

                        result = api_request(
                            "POST",
                            f"/{selected_id}/review",
                            json={
                                "decision": "rejected",
                                "reviewer_notes": reviewer_notes
                            }
                        )

                        if result:
                            st.warning(
                                f"Ticket #{selected_id} rejected."
                            )
                            st.rerun()

with tab4:
    show_analytics_dashboard()
# --------------------------------------------------
# 8. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI Smart Customer Support | Portfolio Prototype | "
    "Human-in-the-loop response management"
)
