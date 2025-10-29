# Mortgage Concierge - AI-Powered Home Buying Assistant

An intelligent AI agent that helps users navigate the home-buying process by providing mortgage options, property recommendations, and answering real estate questions.

## 🏗️ Architecture

**Flow**: `User → API Gateway → LLM Orchestrator → (RAG + Tools + Memory) → LLM → Output`

### Core Components

1. **API Gateway** (`main.py`)
   - FastAPI-based REST API
   - Request authentication and routing
   - Response formatting

2. **LLM Orchestrator** (`orchestrator/`)
   - Coordinates all components
   - Intent analysis and routing
   - Context aggregation

3. **RAG System** (`rag/`)
   - Vector-based knowledge retrieval
   - ChromaDB for storage
   - Sentence transformers for embeddings
   - Pre-loaded mortgage and property knowledge

4. **Tools** (`tools/`)
   - `mortgage_calculator`: Calculate monthly payments, PMI, total costs
   - `property_search`: Search properties by location and criteria
   - `market_analysis`: Get market trends and insights
   - `affordability_calculator`: Determine max home price based on income

5. **Memory** (`memory/`)
   - Conversation history management
   - User preference tracking
   - Redis support for persistence

6. **LLM Integration** (`llm/`)
   - OpenAI and Anthropic support
   - Prompt engineering and templates
   - Structured output generation

## 🚀 Quick Start

### 1. Setup Environment

```powershell
# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Configure environment
Copy-Item .env.example .env
# Edit .env with your API keys
```

### 2. Initialize Knowledge Base

```python
# Run this once to populate the vector store with mortgage knowledge
python -c "import asyncio; from rag.retriever import RAGRetriever; rag = RAGRetriever(); asyncio.run(rag.initialize_knowledge_base())"
```

### 3. Start the Server

```powershell
# Development mode
python main.py

# Production mode
uvicorn main:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## 📡 API Endpoints

### Chat Interface
```bash
POST /chat
{
  "user_id": "user123",
  "session_id": "session456",
  "message": "What mortgage options do I have for a $400k house?",
  "context": {
    "credit_score": 720,
    "down_payment": 80000
  }
}
```

### Direct Tool Access
```bash
POST /mortgage/quote
{
  "user_id": "user123",
  "property_price": 400000,
  "down_payment": 80000,
  "loan_term_years": 30,
  "credit_score": 720
}
```

```bash
POST /property/search
{
  "user_id": "user123",
  "location": "Seattle, WA",
  "max_price": 500000,
  "min_beds": 3
}
```

## 🧪 Example Usage

### Python Client Example
```python
import httpx
import asyncio

async def chat_with_agent():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/chat",
            json={
                "user_id": "user123",
                "session_id": "session789",
                "message": "I make $120k/year. How much house can I afford?",
                "context": {
                    "annual_income": 120000,
                    "monthly_debts": 500,
                    "down_payment": 50000,
                    "credit_score": 720
                }
            },
            headers={"X-API-Key": "your-api-key"}
        )
        return response.json()

result = asyncio.run(chat_with_agent())
print(result["message"])
```

### cURL Example
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    "user_id": "user123",
    "session_id": "session789",
    "message": "Compare FHA vs Conventional loans",
    "context": {}
  }'
```

## 🛠️ Development

### Project Structure
```
Mortgage_Concierge/
├── main.py                 # FastAPI app & API gateway
├── config.py               # Configuration management
├── orchestrator/           # Agent orchestration logic
│   └── agent_orchestrator.py
├── rag/                    # Retrieval augmented generation
│   └── retriever.py
├── tools/                  # Tool implementations
│   └── tool_executor.py
├── memory/                 # Conversation & user memory
│   └── conversation_memory.py
├── llm/                    # LLM client & prompts
│   ├── llm_client.py
│   └── prompts.py
├── data/                   # Vector store data (created automatically)
└── requirements.txt
```

### Adding New Tools

1. Create a new tool class in `tools/tool_executor.py`:
```python
class MyNewTool(BaseTool):
    @property
    def name(self) -> str:
        return "my_tool"
    
    @property
    def description(self) -> str:
        return "Description of what it does"
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        # Implementation
        return {"result": "data"}
```

2. Register in `ToolExecutor.__init__()`:
```python
self.tools["my_tool"] = MyNewTool()
```

### Adding Knowledge to RAG

```python
from rag.retriever import RAGRetriever

rag = RAGRetriever()
documents = [
    {
        "text": "Your knowledge content here",
        "metadata": {"category": "topic", "source": "manual"}
    }
]
await rag.add_documents(documents, collection_name="mortgage_info")
```

## 🔧 Configuration

Key settings in `.env`:

- `OPENAI_API_KEY`: OpenAI API key for GPT models
- `ANTHROPIC_API_KEY`: Anthropic API key (optional)
- `DEFAULT_LLM_PROVIDER`: Choose "openai" or "anthropic"
- `DEFAULT_MODEL`: Model name (e.g., "gpt-4-turbo-preview")
- `CHROMA_PERSIST_DIR`: Vector store location
- `REDIS_URL`: Redis connection for persistent memory (optional)

## 📊 Features

- ✅ Multi-turn conversational interface
- ✅ Contextual memory across sessions
- ✅ Real-time mortgage calculations
- ✅ Property search integration points
- ✅ Market analysis capabilities
- ✅ Affordability assessments
- ✅ RAG-powered knowledge retrieval
- ✅ User preference tracking
- ✅ Tool orchestration
- ✅ Structured JSON outputs

## 🔐 Security Notes

- Implement proper authentication in production (replace placeholder in `verify_api_key`)
- Secure API keys in environment variables
- Use HTTPS in production
- Implement rate limiting
- Validate and sanitize all inputs

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📞 Support

For issues or questions, please open a GitHub issue.
