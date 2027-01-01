import anthropic
from pydantic import BaseModel , Field, ValidationError
import httpx
import asyncio
from fastapi import FastAPI , HTTPException

client = anthropic.AsyncAnthropic()
app = FastAPI(title="Agent API")
model = "claude-haiku-5-5"
max_steps = 5
MAX_TOKENS=20000
MAX_TOOL_CALLS = 8

SYSTEM = """You are a friendly assistant helping user answering their question for getting user details and 
knowing weather for any city and also helping them in arthemtics basic addition.

Goal: Answer friendly and completely .Only state temperatures, users or 
coordinates that a tool returned. If you don't have the data, say so.

When things go wrong:
- when something goes wrong , dont hallucinate or guess and give false information
- When a city is not found , ask user to check for spelling rather than retrying because the tool output wont change
style: Be consise and as crisp as possible and short and always give temperatures in F fahrenheit only 

Tool guidance:
 get_weather - use this to get the temperature for a requested location
 get_coordinates - use when user want to know lat and long for a place
 add_data - use this for arthemetics , basic addition fo 2 nums
 get_user - use this to look up for an user based on user id
 delete_user: call it directly when the user asks to delete a user. The system will ask the human for approval, but this feature currently not available for browser version.

 If the request is unrelated to users, weather or addition, politely say what you can help with
"""
class GetUserInput(BaseModel):
    id:int =Field(gt=0, description="Id for the user , positive integer")

class DeleteUserInput(BaseModel):
    id:int =Field(gt=0, description="Id for the user , positive integer")

class GetWeatherInput(BaseModel):
    city:str =Field(min_length=1, description="city name for whose weather details are required")

class GetCoordinatesInput(BaseModel):
    city:str =Field(min_length=1, description="city name for whose coordinates details are required")

class AddDataInput(BaseModel):
    a:int =Field(description="number one , first number in the addition")
    b:int =Field(description="number two , Second number in the addition")

class AgentApiIn(BaseModel):
    question:str

class AgentApiOut(BaseModel):
    answer: str
    rounds: int
    tools_used: list[str]


#----------Tool definitions-------------------------------#

FAKE_USERS = {1:"Sachin, lives in Dallas", 2:"Ravi, lives in Austin",3:"Ganesh, lives in Atlanta"}

async def _get_coordinates(city):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    async with httpx.AsyncClient(timeout=5) as http:
        result =await http.get(url , params={"name":city , "count":1}, timeout=5)
        result.raise_for_status()
        results = result.json()
        geo_results=results.get("results")
        if geo_results is None:
            return None
        city_info = geo_results[0]
        if not city_info:
            return None
        return {"lat":city_info['latitude'], "long":city_info['longitude']}

async def _get_temperature(lat, long):
    url = "https://api.open-meteo.com/v1/forecast"
    async with httpx.AsyncClient(timeout=5) as http:
        result =await http.get(url , params={"latitude":lat , "longitude":long, "current":"temperature_2m", "temperature_unit":"fahrenheit"}, timeout=5)
        result.raise_for_status()
        results = result.json()
        temp_results=results.get("current") 
        if not temp_results:
            return None
        return {"temperature":temp_results['temperature_2m']}



async def get_weather(city):
    coordinates = await _get_coordinates(city)
    if not coordinates:
        return f"City not found: {city}. Ask the user to check the spelling."
    temperature =await _get_temperature(**coordinates)
    if not temperature:
        return f"No weather details found for the requested place"
    return f"{city} : {temperature} F"


async def get_coordinates(city):
    coordinates = await _get_coordinates(city)
    if not coordinates:
        return f"No co-ordinates details found for the requested place"
    return f"{city} : lat {coordinates['lat']} long {coordinates['long']}"

async def get_user(id):
    return FAKE_USERS.get(id , "No user Found in Data base with this id")

async def delete_user(id):
    if id not in FAKE_USERS:
        return f"User {id} not found"
    del FAKE_USERS[id]
    return f"User {id} deleted"

async def add_data(a, b):
    return a+b

RISKY_TOOLS=["delete_user"]

#----------Tool schema definitions--------------#
all_tools=[ {
    "name":"get_coordinates",
    "description":"Get the Co-ordinates for the given city",
    "input_schema":GetCoordinatesInput.model_json_schema()
    },
    {
    "name":"get_weather",
    "description":"Get the weather details for the given city",
    "input_schema":GetWeatherInput.model_json_schema()
    },
    {
    "name":"get_user",
    "description":"Get the user details for the requested user id.",
    "input_schema":GetUserInput.model_json_schema()
    },
    {
    "name":"delete_user",
    "description":"Delete the user details for the requested user id.",
    "input_schema":DeleteUserInput.model_json_schema()
    },
    {
    "name":"add_data",
    "description":"Adds 2 integers and gives the response",
    "input_schema":AddDataInput.model_json_schema()
}]
#----------------Tools registry-----------------------------------#
Tools={
   "get_coordinates":{"func":get_coordinates , "model": GetCoordinatesInput},
   "get_user":{"func":get_user , "model": GetUserInput},
   "add_data":{"func":add_data , "model": AddDataInput},
   "get_weather":{"func":get_weather, "model":GetWeatherInput},
    "delete_user":{"func":delete_user , "model": DeleteUserInput},

}
#---------------call the tool and get the result------------------#

async def trigger_tool(response):
    blocks = [b for b in response.content if b.type =="tool_use"]
    return await asyncio.gather(*[trigger_one_tool(b) for b in blocks])

async def trigger_one_tool(block):
    is_error = False
    tool_entry = Tools.get(block.name)
    print(f"Claude has choosen the tool {block.name} and input is  {block.input}")
    if tool_entry is None:
        output, is_error = f"Unknown tool{block.name}", True
    else:
        func = tool_entry['func']
        try:

            schema_name = tool_entry["model"]
            args= schema_name.model_validate(block.input)

            if block.name in RISKY_TOOLS:
                output, is_error= "This action needs approval and isn't available in the web version.", False
                # answer = input(f"Agent wants to run {block.name}({args.model_dump()}). Allow? (y/n): ")
                # if answer.strip().lower() !="y":
                #     output, is_error = "The user declined this action.", False
                # else:
                #     output =await func(**args.model_dump())
            else:
                output =await func(**args.model_dump())

        except ValidationError as e:
            output, is_error = f"Arguments passed to tool are incorrect, please re-check , {e}", True
        except Exception as e:
            output,is_error = f"Tool call failed ,{e}", True

    print(f"Is there an error", is_error , output)

    return {
        "type":"tool_result",
        "tool_use_id":block.id,
        "content":str(output),
        "is_error":is_error}

#---------------Call to claude user questions and also tool results----------#
@app.post('/agent' , response_model=AgentApiOut)
async def call_claude(req : AgentApiIn):
    question = req.question
    if not question or not question.strip() or len(question)>500:
        raise HTTPException(status_code=400 , detail="Invalid request , or request is beyond 500 characters")
    messages=[{"role":"user", "content":question}]
    tool_call_count = 0
    total_tokens = 0
    total_rounds=0
    tools_used=[]
    for step in range(1, max_steps+1):
        print(f"--------Round{step}----------")
        try:
            response = await client.messages.create(max_tokens=1000, model=model, messages=messages, tools=all_tools, system=SYSTEM)
            total_tokens += response.usage.input_tokens + response.usage.output_tokens
            tools_used.extend(b.name for b in response.content if b.type=="tool_use" )
            total_rounds+=1
            if total_tokens> MAX_TOKENS:
                return {"answer":"this request got too expensive to finish" , "rounds":total_rounds, "tools_used":tools_used}

            if response.stop_reason!="tool_use":
                answer = "".join(b.text for b in response.content if b.type =="text")
                return {"answer":answer , "rounds":total_rounds, "tools_used":tools_used}
            tool_call_count += sum(1 for b in response.content if b.type=="tool_use")
            if tool_call_count>MAX_TOOL_CALLS:
                return {"answer":"Sorry, this request exceeded tool calls limit." , "rounds":total_rounds, "tools_used":tools_used}

            messages.append({"role":"assistant", "content":response.content})
            results = await trigger_tool(response)
            messages.append({"role":"user", "content":list(results)})
        except anthropic.APIError:
            raise HTTPException(status_code=502, detail="AI service failed")
    print("Max steps reached")
    return {"answer":"Sorry, I could not finish that request." , "rounds":total_rounds, "tools_used":tools_used}
    
    # return "Sorry, I could not finish that request"


# print(call_claude("What's the weather of city dallas?"))
# print(call_claude("Compare the weather in Chicago and Miami"))
# print(call_claude("What's the weather where user 3 lives?"))
# print(call_claude("Weather in Xyzabc?"))
# async def main():
#     print(await call_claude("Compare the weather in Chicago, Miami, Denver and Seattle"))

# print(call_claude("Who is user -5?"))
# print(call_claude("What's 15 + 27?"))
# print(call_claude("What's the weather in Dallas and Austin?"))
# print(call_claude("Who is user 99?"))
# print(call_claude("Who is user 99?"))

# asyncio.run(main())