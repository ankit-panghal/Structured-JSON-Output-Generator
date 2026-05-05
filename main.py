from fastapi import FastAPI
from pydantic import BaseModel
import os,json
from dotenv import load_dotenv
from google import genai

load_dotenv()

app = FastAPI()

@app.get('/')
def main():
    return {"message" : "Running...."}

class Input(BaseModel):
    text: str

class Output(BaseModel):
    topic: str
    summary: str
    sentiment: str
    status : str

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def promptFn(text):
    return f"""Explain clearly like I am 10 years old. Make it short and clear.

    Rules:
    - Always return valid JSON only.
    - If the user's text is nonsense or empty, set status to "fail".

    ### Examples of how to respond:

    Example 1 (Factual):
    User: "How does the internet work?"
    Output: {{
        "topic": "The Internet",
        "summary": "A giant web of cables connecting computers worldwide so they can talk to each other.",
        "sentiment": "neutral",
        "status": "success"
    }}

    Example 2 (Opinion/Feeling):
    User: "I hate eating broccoli!"
    Output: {{
        "topic": "Eating Vegetables",
        "summary": "You really don't like the taste of green veggies right now.",
        "sentiment": "negative",
        "status": "success"
    }}

    Example 3 (Greeting/Small Talk):
    User: "Hey there, how's it going?"
    Output: {{
        "topic": "Greeting",
        "summary": "The user is saying hello and being friendly.",
        "sentiment": "positive",
        "status": "success"
    }}

    ### Actual Task:
    User Question: {text}
    Output:"""
    
@app.post('/generate-json')
def genJson(data:Input) -> Output:
    
    try:
     response = client.models.generate_content(
        model="gemini-3-flash-preview", contents= promptFn(data.text),
        config={"response_mime_type": "application/json"} # um 'Here is your JSON' zu vermeiden
     )
     output = response.text
     if not output: # ""
      return Output(topic=data.text,summary="No Text found",sentiment="neutral",status="fail")
     
     parsed_output = json.loads(output)
     validated_reponse = Output(topic=parsed_output['topic'],summary=parsed_output['summary'],sentiment=parsed_output['sentiment'],status="success")
     return validated_reponse
    
    except json.JSONDecodeError as error:
     return Output(topic=data.text,summary=str(error),sentiment="neutral",status="fail")
    except (ValueError, AttributeError) as error:
       return Output(topic=data.text,summary=str(error),sentiment="neutral",status="fail")
    except Exception as error:
       return Output(topic=data.text,summary=str(error),sentiment="neutral",status="fail")
