"""
Client example for interacting with the Mortgage Concierge API
"""
import httpx
import asyncio
import json


class MortgageConiergeClient:
    """Python client for the Mortgage Concierge API."""
    
    def __init__(self, base_url: str = "http://localhost:8000", api_key: str = None):
        self.base_url = base_url
        self.headers = {}
        if api_key:
            self.headers["X-API-Key"] = api_key
    
    async def chat(self, user_id: str, session_id: str, message: str, context: dict = None):
        """Send a chat message to the agent."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/chat",
                json={
                    "user_id": user_id,
                    "session_id": session_id,
                    "message": message,
                    "context": context or {}
                },
                headers=self.headers,
                timeout=30.0
            )
            return response.json()
    
    async def get_mortgage_quote(
        self,
        user_id: str,
        property_price: float,
        down_payment: float,
        loan_term_years: int = 30,
        credit_score: int = None
    ):
        """Get a mortgage quote calculation."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/mortgage/quote",
                json={
                    "user_id": user_id,
                    "property_price": property_price,
                    "down_payment": down_payment,
                    "loan_term_years": loan_term_years,
                    "credit_score": credit_score
                },
                headers=self.headers
            )
            return response.json()
    
    async def search_properties(
        self,
        user_id: str,
        location: str,
        max_price: float = None,
        min_beds: int = None
    ):
        """Search for properties."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/property/search",
                json={
                    "user_id": user_id,
                    "location": location,
                    "max_price": max_price,
                    "min_beds": min_beds
                },
                headers=self.headers
            )
            return response.json()
    
    async def get_conversation_history(self, session_id: str):
        """Get conversation history for a session."""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/conversation/{session_id}",
                headers=self.headers
            )
            return response.json()


async def example_usage():
    """Example of using the client."""
    # Initialize client
    client = MortgageConiergeClient()
    
    user_id = "demo_user_123"
    session_id = "demo_session_456"
    
    print("=== Mortgage Concierge Client Example ===\n")
    
    # 1. Start conversation
    print("1. Starting conversation...")
    response = await client.chat(
        user_id=user_id,
        session_id=session_id,
        message="Hi, I'm interested in buying my first home. Can you help?",
        context={}
    )
    print(f"Agent: {response['message']}\n")
    
    # 2. Ask about affordability
    print("2. Asking about affordability...")
    response = await client.chat(
        user_id=user_id,
        session_id=session_id,
        message="I make $100,000 per year and have $40,000 saved. How much can I afford?",
        context={
            "annual_income": 100000,
            "down_payment": 40000,
            "monthly_debts": 400,
            "credit_score": 720
        }
    )
    print(f"Agent: {response['message']}")
    print(f"Tools used: {response['tools_used']}\n")
    
    # 3. Get mortgage quote
    print("3. Getting mortgage quote...")
    quote = await client.get_mortgage_quote(
        user_id=user_id,
        property_price=350000,
        down_payment=40000,
        credit_score=720
    )
    print(f"Mortgage Quote: {json.dumps(quote, indent=2)}\n")
    
    # 4. Search properties
    print("4. Searching properties...")
    properties = await client.search_properties(
        user_id=user_id,
        location="Seattle, WA",
        max_price=400000,
        min_beds=2
    )
    print(f"Found {properties['result']['count']} properties\n")
    
    # 5. Continue conversation
    print("5. Continuing conversation...")
    response = await client.chat(
        user_id=user_id,
        session_id=session_id,
        message="What's the difference between FHA and conventional loans?",
        context={}
    )
    print(f"Agent: {response['message']}\n")
    
    # 6. Get conversation history
    print("6. Retrieving conversation history...")
    history = await client.get_conversation_history(session_id)
    print(f"Total messages: {len(history['messages'])}")
    for i, msg in enumerate(history['messages'][-3:], 1):
        print(f"  [{i}] {msg['role']}: {msg['content'][:80]}...")


if __name__ == "__main__":
    asyncio.run(example_usage())
