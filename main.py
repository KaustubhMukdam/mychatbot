import os
from typing import List, Optional
from fastapi import FastAPI, Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MY_CHATBOT_API_KEY = os.getenv("MY_CHATBOT_API_KEY")

if not GROQ_API_KEY or not MY_CHATBOT_API_KEY:
    raise ValueError("Missing environment variables: Ensure GROQ_API_KEY and MY_CHATBOT_API_KEY are set.")

# Initialize Groq Client
client = Groq(api_key=GROQ_API_KEY)

# Initialize FastAPI App
app = FastAPI(
    title="Chatbot Backend Service",
    description="Endpoint for interacting with a Llama-3.3-70B powered Chatbot",
    version="1.0.0"
)

# CORS configuration to allow your frontend / other widgets to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production to match your specific frontend domains
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security Definition
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def get_api_key(api_key_header: str = Security(api_key_header)) -> str:
    """Dependency to check if the incoming API key matches our custom key."""
    if api_key_header == MY_CHATBOT_API_KEY:
        return api_key_header
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Could not validate credentials",
    )

# Pydantic Models for Request Validation
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    system_prompt: Optional[str] = "You are a highly capable and friendly assistant."
    temperature: Optional[float] = 0.5
    max_tokens: Optional[int] = 1024

class ChatResponse(BaseModel):
    response: str
    role: str = "assistant"

@app.get("/")
def read_root():
    return FileResponse("index.html")

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, api_key: str = Depends(get_api_key)):
    """
    Main Endpoint for the Chatbot.
    Requires 'X-API-Key' in headers.
    """
    try:
        # Construct the messages payload for Groq
        messages_payload = []
        
        # Add the system prompt first
        if request.system_prompt:
            messages_payload.append({
                "role": "system",
                "content": request.system_prompt
            })
            
        # Add the history and current user message
        for msg in request.messages:
            messages_payload.append({
                "role": msg.role,
                "content": msg.content
            })
            
        # Call Groq API with Llama 3.3 70B model
        chat_completion = client.chat.completions.create(
            messages=messages_payload,
            model="llama-3.3-70b-versatile",
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=False,
        )
        
        response_text = chat_completion.choices[0].message.content
        
        return ChatResponse(response=response_text)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")
