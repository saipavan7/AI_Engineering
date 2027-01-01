import anthropic
from fastapi import FastAPI , HTTPException
from pydantic import BaseModel
from typing import Literal

app = FastAPI(title="Ticket Classifier")
client = anthropic.AsyncAnthropic()
SYSTEM = "You are a smart ticket classifier. needs_human is true for angry customers, money issues, or anything a bot can't fix."

class Ticket(BaseModel):
    category:Literal["billing", "bug", "feature_request", "other"]
    urgency:Literal["Low", "Medium", "High"]
    summary:str
    needs_human:bool

class TicketIn(BaseModel):
    text:str


@app.post('/classify', response_model=Ticket)
async def classify(ticket: TicketIn):
    if not ticket.text:
         raise HTTPException(status_code=400, detail="No Input Error")
    try:
        response = await client.messages.parse(
            model="claude-haiku-5-5",
            max_tokens=500,
            system=SYSTEM,
            messages=[{"role": "user", "content": f"Classify the ticket: {ticket.text}"}],
            output_format=Ticket
        )
        if response.parsed_output is None:
             raise HTTPException(status_code=502, detail="No response , please try again")
        return response.parsed_output
    except anthropic.APIError as e:
            print("API call failed", e)
            raise HTTPException(status_code=502, detail="API call failed")