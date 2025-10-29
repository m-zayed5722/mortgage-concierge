"""
API Gateway - Entry point for all requests
Handles authentication, rate limiting, and request routing
"""
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
import logging

from config import settings
from orchestrator.agent_orchestrator import AgentOrchestrator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Mortgage Concierge AI Agent",
    description="Intelligent home-buying assistant with mortgage options and property Q&A",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize orchestrator
orchestrator = AgentOrchestrator()


# Request/Response Models
class Message(BaseModel):
    """Individual message in a conversation."""
    role: str = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")
    timestamp: Optional[datetime] = None


class ChatRequest(BaseModel):
    """Chat request from user."""
    user_id: str = Field(..., description="Unique user identifier")
    session_id: str = Field(..., description="Conversation session ID")
    message: str = Field(..., description="User's message")
    context: Optional[Dict[str, Any]] = Field(default={}, description="Additional context (location, budget, etc.)")


class ChatResponse(BaseModel):
    """Response from the AI agent."""
    message: str = Field(..., description="Assistant's response")
    sources: Optional[List[Dict[str, Any]]] = Field(default=[], description="RAG sources used")
    tools_used: Optional[List[str]] = Field(default=[], description="Tools invoked")
    metadata: Optional[Dict[str, Any]] = Field(default={}, description="Additional metadata")


class MortgageQuoteRequest(BaseModel):
    """Request for mortgage quote calculation."""
    user_id: str
    property_price: float = Field(..., gt=0, description="Property price in USD")
    down_payment: float = Field(..., ge=0, description="Down payment amount")
    loan_term_years: int = Field(30, ge=10, le=30, description="Loan term in years")
    credit_score: Optional[int] = Field(None, ge=300, le=850, description="Credit score")
    zip_code: Optional[str] = Field(None, description="Property ZIP code")


class PropertySearchRequest(BaseModel):
    """Request to search for properties."""
    user_id: str
    location: str = Field(..., description="City, state, or ZIP code")
    max_price: Optional[float] = Field(None, description="Maximum price")
    min_beds: Optional[int] = Field(None, description="Minimum bedrooms")
    property_type: Optional[str] = Field(None, description="Property type (house, condo, etc.)")


# Authentication dependency (placeholder - implement proper auth)
async def verify_api_key(x_api_key: str = Header(None)):
    """Verify API key from request header."""
    if settings.environment == "development":
        return True
    if not x_api_key or x_api_key != settings.api_secret_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return True


# API Endpoints
@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "Mortgage Concierge AI Agent",
        "status": "running",
        "version": "1.0.0"
    }


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
async def chat(request: ChatRequest):
    """
    Main chat endpoint - processes user messages through the orchestrator.
    
    Flow: API Gateway → Orchestrator → (RAG + Tools + Memory) → LLM → Response
    """
    try:
        logger.info(f"Chat request from user {request.user_id}, session {request.session_id}")
        
        # Pass to orchestrator
        response = await orchestrator.process_message(
            user_id=request.user_id,
            session_id=request.session_id,
            message=request.message,
            context=request.context
        )
        
        return ChatResponse(**response)
    
    except Exception as e:
        logger.error(f"Error processing chat: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.post("/mortgage/quote", dependencies=[Depends(verify_api_key)])
async def get_mortgage_quote(request: MortgageQuoteRequest):
    """
    Get mortgage quote using the mortgage calculator tool.
    """
    try:
        result = await orchestrator.execute_tool(
            tool_name="mortgage_calculator",
            parameters=request.dict()
        )
        return result
    
    except Exception as e:
        logger.error(f"Error calculating mortgage: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/property/search", dependencies=[Depends(verify_api_key)])
async def search_properties(request: PropertySearchRequest):
    """
    Search for properties using property search tools.
    """
    try:
        result = await orchestrator.execute_tool(
            tool_name="property_search",
            parameters=request.dict()
        )
        return result
    
    except Exception as e:
        logger.error(f"Error searching properties: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/conversation/{session_id}", dependencies=[Depends(verify_api_key)])
async def get_conversation_history(session_id: str):
    """
    Retrieve conversation history for a session.
    """
    try:
        history = await orchestrator.get_conversation_history(session_id)
        return {"session_id": session_id, "messages": history}
    
    except Exception as e:
        logger.error(f"Error retrieving history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/conversation/{session_id}", dependencies=[Depends(verify_api_key)])
async def clear_conversation(session_id: str):
    """
    Clear conversation history for a session.
    """
    try:
        await orchestrator.clear_conversation(session_id)
        return {"message": f"Conversation {session_id} cleared"}
    
    except Exception as e:
        logger.error(f"Error clearing conversation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.environment == "development"
    )
