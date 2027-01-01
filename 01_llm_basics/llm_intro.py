import anthropic

client = anthropic.Anthropic()
SYSTEM = "Reply in a friendly, polite way. Keep replies as short as possible."
messages = []

while True:
    user_input = input("You: ")
    if not user_input.strip():
        continue 
    if user_input.strip().lower() == "quit":
        break

    messages.append({"role":"user", "content":user_input})
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=500,
        system=SYSTEM,
        messages=messages
    )
    reply = ""
    for block in response.content:
        if block.type == "text":
            reply += block.text
    if not reply:
         print("No response , try again")
         messages.pop()
         continue
    print(f"LLM : {reply}")
    new_resp = {"role":"assistant", "content":reply}
    messages.append(new_resp)
    print(f"Input : {response.usage.input_tokens} , Output : {response.usage.output_tokens}")

print("Bye!")

# print(response.content[0].text)

# print(response.stop_reason)

# print("Tokens:", response.usage.input_tokens, "in /", response.usage.output_tokens, "out")