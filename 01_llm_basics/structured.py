import anthropic
from typing import Literal
from pydantic import BaseModel
client = anthropic.Anthropic()

SYSTEM = "You are a smart ticket classifier. needs_human is true for angry customers, money issues, or anything a bot can't fix."

class Ticket(BaseModel):
    category:Literal["billing", "bug", "feature_request", "other"]
    urgency:Literal["Low", "Medium", "High"]
    summary:str
    needs_human:bool


tickets = ["You charged me twice after I canceled my subscription! Refund my $49.99 immediately or I’m disputing it with my bank.",
           "In dark mode, the 'Save' button text on the settings page is too dark to read. Still clickable, just hard to see.",
           "It would be great if we could export our weekly completed tasks to a CSV file."]


for ticket in tickets:

    try:
        response = client.messages.parse(
                model="claude-haiku-5-5",
                max_tokens=500,
                system=SYSTEM,
                messages=[{"role": "user", "content": f"Classify the ticket: {ticket}"}],
                output_format=Ticket
            )
    except anthropic.APIError as e:
        print("API call failed", e)
        continue

    output = response.parsed_output

    if output is None:
        print("Could not classify:", ticket)
        continue

    for field,value in output:
        print(f"{field}:{value}")
    # print(output.category , output.summary, output.urgency , output.needs_human)
    if output.needs_human:
        print("This ticket needs human in the loop")
    print("====================================================================")