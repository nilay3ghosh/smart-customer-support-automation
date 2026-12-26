
from fastapi import APIRouter, HTTPException

from app.api.schemas import TicketCreateRequest, TicketReviewRequest
from app.services.ticket_service import (
    create_ticket,
    get_ticket,
    list_tickets,
    review_ticket
)

router = APIRouter(prefix="/api/tickets", tags=["Tickets"])


@router.post("/")
def submit_ticket(request: TicketCreateRequest):

    try:
        return create_ticket(request.customer_message)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ticket processing failed: {str(error)}"
        )


@router.get("/")
def get_all_tickets():
    return list_tickets()


@router.get("/{ticket_id}")
def get_ticket_details(ticket_id: int):

    ticket = get_ticket(ticket_id)

    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    return ticket


@router.post("/{ticket_id}/review")
def submit_review(ticket_id: int, request: TicketReviewRequest):

    try:
        return review_ticket(
            ticket_id=ticket_id,
            decision=request.decision,
            approved_response=request.approved_response,
            reviewer_notes=request.reviewer_notes
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
