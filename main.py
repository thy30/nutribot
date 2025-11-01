from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import google.generativeai as genai
import os
from typing import Optional
import uvicorn
from dotenv import load_dotenv

load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="Gemini ChatBot API", version="1.0.0")

# Configure CORS for Flutter app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development only. Restrict in production.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class ChatRequest(BaseModel):
    message: str
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None

class ChatResponse(BaseModel):
    status: str
    response: Optional[str] = None
    error: Optional[str] = None
    conversation_id: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    message: str

# Configure Gemini
try:
    # Replace with your actual Gemini API key
    genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
    model = genai.GenerativeModel("gemini-2.5-flash-lite")
    gemini_available = True
except Exception as e:
    print(f"Gemini configuration failed: {e}")
    gemini_available = False

# Store conversation history (in production, use a database)
conversations = {}

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return HealthResponse(
        status="success",
        message="Gemini ChatBot API is running!"
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    if gemini_available:
        return HealthResponse(
            status="healthy",
            message="API and Gemini are available"
        )
    else:
        return HealthResponse(
            status="unhealthy",
            message="Gemini API is not configured properly"
        )

@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_gemini(chat_request: ChatRequest):
    """
    Chat endpoint that receives user message and returns Gemini response
    """
    try:
        if not gemini_available:
            raise HTTPException(status_code=503, detail="Gemini API not available")
        
        user_message = chat_request.message.strip()
        
        if not user_message:
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        # Get or create conversation history
        conv_id = chat_request.conversation_id or "default"
        if conv_id not in conversations:
            conversations[conv_id] = []
        
        # Add user message to conversation history
        conversations[conv_id].append({"role": "user", "content": user_message})
        
        # Generate response using Gemini
        response = model.generate_content(user_message)
        
        bot_response = response.text
        
        # Add bot response to conversation history
        conversations[conv_id].append({"role": "assistant", "content": bot_response})
        
        # Keep only last 20 messages to prevent memory issues
        if len(conversations[conv_id]) > 20:
            conversations[conv_id] = conversations[conv_id][-10:]
        
        return ChatResponse(
            status="success",
            response=bot_response,
            error=None,
            conversation_id=conv_id
        )
        
    except Exception as e:
        return ChatResponse(
            status="error",
            response=None,
            error=f"Failed to generate response: {str(e)}",
            conversation_id=chat_request.conversation_id
        )

@app.get("/api/conversation/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get conversation history"""
    if conversation_id in conversations:
        return {
            "status": "success",
            "conversation": conversations[conversation_id],
            "conversation_id": conversation_id
        }
    else:
        raise HTTPException(status_code=404, detail="Conversation not found")

@app.delete("/api/conversation/{conversation_id}")
async def clear_conversation(conversation_id: str):
    """Clear conversation history"""
    if conversation_id in conversations:
        del conversations[conversation_id]
        return {"status": "success", "message": "Conversation cleared"}
    else:
        raise HTTPException(status_code=404, detail="Conversation not found")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # Allow connections from any IP
        port=5000,
        reload=True  # Auto-reload on code changes
    )