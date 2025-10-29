# AI Agent Instructions - Mortgage Concierge

## Architecture Overview

This is an **AI Agent for home-buying assistance** following the flow:
**User → API Gateway → LLM Orchestrator → (RAG + Tools + Memory) → LLM → Output**

### Core Pattern
The `AgentOrchestrator` is the brain that:
1. Analyzes user intent using lightweight LLM call
2. Retrieves relevant knowledge from RAG (ChromaDB)
3. Executes necessary tools (mortgage calc, property search)
4. Aggregates context from memory (conversation + user prefs)
5. Builds comprehensive prompt for final LLM generation
6. Stores interaction in memory for continuity

## Key Components

### 1. API Gateway (`main.py`)
- FastAPI app with CORS middleware
- All endpoints require `X-API-Key` header (except in dev mode)
- Main endpoint: `POST /chat` - processes messages through orchestrator
- Direct tool endpoints: `/mortgage/quote`, `/property/search`
- Models use Pydantic for validation

### 2. Orchestrator (`orchestrator/agent_orchestrator.py`)
- **Critical flow**: `process_message()` coordinates all components
- Intent classification happens BEFORE retrieval/tools (see `_analyze_intent()`)
- RAG query uses `k=3` documents by default
- Tools executed in parallel when multiple needed
- Conversation history limited to last 5 messages in prompts

### 3. RAG System (`rag/retriever.py`)
- Uses **sentence-transformers/all-MiniLM-L6-v2** for embeddings
- Three collections: `mortgage_info`, `property_info`, `faq`
- Initialize knowledge: `await rag.initialize_knowledge_base()`
- Documents have `.text`, `.metadata`, `.score` attributes
- Similarity scores are `1 - distance`

### 4. Tools (`tools/tool_executor.py`)
- All tools inherit from `BaseTool` ABC
- Required properties: `name`, `description`
- Required method: `async execute(**kwargs) -> Dict[str, Any]`
- Available tools:
  - `mortgage_calculator`: Calculates payments, PMI, taxes
  - `property_search`: Mock API (integrate real estate APIs here)
  - `market_analysis`: Market trends (mock data)
  - `affordability_calculator`: Max house price from income

### 5. Memory (`memory/conversation_memory.py`)
- Supports in-memory + optional Redis persistence
- Two storage types: conversations (by session_id) and user_contexts (by user_id)
- Redis keys: `conversation:{session_id}`, `user_context:{user_id}`
- TTL: 7 days for conversations, 30 days for user context
- Use `get_recent_context()` for formatted history strings

### 6. LLM Integration (`llm/`)
- **llm_client.py**: Supports OpenAI and Anthropic
- Switch provider via `settings.default_llm_provider`
- `generate()`: Simple text generation
- `generate_structured()`: JSON output using function calling (OpenAI only)
- **prompts.py**: Central prompt management
  - `SYSTEM_PROMPT`: Core agent persona
  - `build_prompt()`: Aggregates all context sources
  - Intent prompt returns JSON: `{needs_knowledge, tools[], category}`

## Development Workflows

### Adding New Tool
1. Create class in `tools/tool_executor.py` extending `BaseTool`
2. Implement `name`, `description`, `execute()`
3. Register in `ToolExecutor.__init__()`: `self.tools["new_tool"] = NewTool()`
4. Update intent prompt in `prompts.py` to include tool name

### Adding Knowledge to RAG
```python
await rag.add_documents([
    {"text": "...", "metadata": {"category": "...", "topic": "..."}}
], collection_name="mortgage_info")  # or property_info, faq
```

### Testing Orchestrator Flow
```python
orchestrator = AgentOrchestrator()
response = await orchestrator.process_message(
    user_id="test", session_id="test123",
    message="Calculate payment for $400k house",
    context={"down_payment": 80000}
)
```

## Configuration Patterns

- All settings in `config.py` using Pydantic Settings
- Environment vars auto-loaded from `.env`
- ChromaDB persists to `settings.chroma_persist_dir`
- LLM temperature: 0.7 for chat, 0.3 for intent/structured

## Critical Implementation Notes

1. **Intent Analysis First**: Don't skip `_analyze_intent()` - it determines which components activate
2. **Tool Parameters**: Extract from both `message` and `context` dict
3. **Prompt Assembly**: Order matters in `build_prompt()` - context → history → RAG → tools → user message
4. **Memory Updates**: Always call `add_message()` for BOTH user and assistant after generation
5. **Error Handling**: All async methods should try/catch and log errors

## Common Pitfalls

- ❌ Don't call RAG for every message - check intent first
- ❌ Don't forget to initialize knowledge base on first run
- ❌ Don't hardcode API keys - use settings
- ❌ Don't return raw tool results - format in prompts
- ❌ Property search is **mock data** - integrate real APIs

## Integration Points

### External APIs to Connect
- **Property Search**: Zillow API, Realtor.com, Redfin
- **Mortgage Rates**: Freddie Mac API, Zillow Mortgage API
- **Market Data**: Census data, Zillow Research API
- **Credit Check**: Experian, TransUnion (for real apps)

### Database Schema (if adding persistence)
- Users: id, preferences, credit_info
- Sessions: id, user_id, created_at
- Messages: session_id, role, content, timestamp
- Properties: zillow_id, address, price, beds, baths

## Testing Strategy

1. Unit test individual tools with known inputs
2. Test RAG retrieval with sample queries
3. Test orchestrator with mocked components
4. Integration test full flow with `/chat` endpoint
5. Test memory persistence if Redis enabled

## Performance Considerations

- ChromaDB queries are synchronous - wrap in asyncio if needed
- Limit conversation history (currently 5 messages)
- Summarize long conversations before context overflow
- Cache frequently accessed user contexts
- Rate limit expensive LLM calls

## When Modifying This Codebase

- **Adding features**: Start at orchestrator, decide which components involved
- **Debugging**: Check logs - all components log at INFO level
- **Scaling**: Move memory to Redis, add API rate limiting, cache embeddings
- **Security**: Implement proper JWT auth, input validation, API key rotation
