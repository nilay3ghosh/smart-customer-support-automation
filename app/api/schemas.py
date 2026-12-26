
from typing import Optional, Literal

from pydantic import BaseModel, Field


class TicketCreateRequest(BaseModel):
    customer_message: str = Field(min_length=3, max_length=10000)


class TicketReviewRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    approved_response: Optional[str] = None
    reviewer_notes: Optional[str] = None
