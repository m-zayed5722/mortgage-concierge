"""
Example usage and testing script for the Mortgage Concierge AI Agent
Run this to test the agent functionality
"""
import asyncio
import json
from orchestrator.agent_orchestrator import AgentOrchestrator
from rag.retriever import RAGRetriever


async def test_mortgage_calculation():
    """Test mortgage calculator tool."""
    print("\n=== Testing Mortgage Calculator ===")
    orchestrator = AgentOrchestrator()
    
    response = await orchestrator.process_message(
        user_id="test_user",
        session_id="test_session_1",
        message="I want to buy a $400,000 house with $80,000 down. What would my monthly payment be?",
        context={
            "property_price": 400000,
            "down_payment": 80000,
            "credit_score": 720
        }
    )
    
    print(f"Response: {response['message']}")
    print(f"Tools used: {response['tools_used']}")
    print(f"Sources: {len(response['sources'])} documents")


async def test_rag_retrieval():
    """Test RAG knowledge retrieval."""
    print("\n=== Testing RAG Retrieval ===")
    rag = RAGRetriever()
    
    # Initialize knowledge base first
    await rag.initialize_knowledge_base()
    
    # Test queries
    queries = [
        "What is an FHA loan?",
        "How much down payment do I need?",
        "What factors affect interest rates?"
    ]
    
    for query in queries:
        results = await rag.retrieve(query, k=2)
        print(f"\nQuery: {query}")
        for i, doc in enumerate(results, 1):
            print(f"  [{i}] {doc.text[:100]}... (score: {doc.score:.3f})")


async def test_conversation_flow():
    """Test multi-turn conversation with memory."""
    print("\n=== Testing Conversation Flow ===")
    orchestrator = AgentOrchestrator()
    session_id = "test_session_2"
    user_id = "test_user"
    
    conversations = [
        "Hi, I'm looking to buy my first home",
        "I make $100,000 per year and have $30,000 saved",
        "How much house can I afford?",
        "What about FHA loans?"
    ]
    
    for message in conversations:
        print(f"\nUser: {message}")
        
        response = await orchestrator.process_message(
            user_id=user_id,
            session_id=session_id,
            message=message,
            context={}
        )
        
        print(f"Assistant: {response['message']}")


async def test_affordability():
    """Test affordability calculator."""
    print("\n=== Testing Affordability Calculator ===")
    orchestrator = AgentOrchestrator()
    
    response = await orchestrator.process_message(
        user_id="test_user",
        session_id="test_session_3",
        message="How much house can I afford with $120k income and $500 monthly debts?",
        context={
            "annual_income": 120000,
            "monthly_debts": 500,
            "down_payment": 50000,
            "credit_score": 740
        }
    )
    
    print(f"Response: {response['message']}")
    print(f"Tools used: {response['tools_used']}")


async def test_property_search():
    """Test property search tool."""
    print("\n=== Testing Property Search ===")
    orchestrator = AgentOrchestrator()
    
    response = await orchestrator.process_message(
        user_id="test_user",
        session_id="test_session_4",
        message="Find me 3-bedroom homes under $500k in Seattle",
        context={
            "location": "Seattle, WA",
            "max_price": 500000,
            "min_beds": 3
        }
    )
    
    print(f"Response: {response['message']}")
    print(f"Tools used: {response['tools_used']}")


async def run_all_tests():
    """Run all test scenarios."""
    print("=" * 60)
    print("MORTGAGE CONCIERGE AI AGENT - TEST SUITE")
    print("=" * 60)
    
    try:
        # Initialize RAG first
        rag = RAGRetriever()
        await rag.initialize_knowledge_base()
        print("\n✓ Knowledge base initialized")
        
        # Run tests
        await test_mortgage_calculation()
        await test_rag_retrieval()
        await test_affordability()
        await test_property_search()
        await test_conversation_flow()
        
        print("\n" + "=" * 60)
        print("✓ All tests completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run tests
    asyncio.run(run_all_tests())
