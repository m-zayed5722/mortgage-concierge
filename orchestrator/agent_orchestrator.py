"""
Agent Orchestrator - Coordinates RAG, Tools, Memory, and LLM
Central brain of the AI agent that decides when to use each component
"""
import logging
from typing import Dict, Any, List, Optional
import json

from rag.retriever import RAGRetriever
from tools.tool_executor import ToolExecutor
from memory.conversation_memory import ConversationMemory
from llm.llm_client import LLMClient
from llm.prompts import PromptManager

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """
    Orchestrates the flow: RAG → Tools → Memory → LLM
    Decides which components to invoke based on user query
    """
    
    def __init__(self):
        """Initialize all components."""
        self.rag = RAGRetriever()
        self.tools = ToolExecutor()
        self.memory = ConversationMemory()
        self.llm = LLMClient()
        self.prompts = PromptManager()
        
        logger.info("Agent Orchestrator initialized")
    
    async def process_message(
        self,
        user_id: str,
        session_id: str,
        message: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Main processing pipeline for user messages.
        
        Flow:
        1. Retrieve conversation history from Memory
        2. Analyze intent and determine required components
        3. Query RAG for relevant context
        4. Execute necessary Tools
        5. Build prompt with all context
        6. Call LLM for response
        7. Store in Memory
        8. Return formatted response
        """
        try:
            # Step 1: Get conversation history
            history = await self.memory.get_history(session_id)
            logger.info(f"Retrieved {len(history)} messages from history")
            
            # Step 2: Analyze intent
            intent = await self._analyze_intent(message)
            logger.info(f"Detected intent: {intent}")
            
            # Step 3: Retrieve relevant knowledge from RAG
            rag_results = []
            if intent.get("needs_knowledge", True):
                rag_results = await self.rag.retrieve(
                    query=message,
                    k=3,
                    filters={"category": intent.get("category")}
                )
                logger.info(f"Retrieved {len(rag_results)} documents from RAG")
            
            # Step 4: Execute tools if needed
            tool_results = []
            tools_used = []
            if intent.get("tools"):
                for tool_name in intent["tools"]:
                    tool_params = self._extract_tool_params(message, tool_name, context)
                    result = await self.tools.execute(tool_name, tool_params)
                    tool_results.append(result)
                    tools_used.append(tool_name)
                logger.info(f"Executed tools: {tools_used}")
            
            # Step 5: Build comprehensive prompt
            prompt = self.prompts.build_prompt(
                user_message=message,
                conversation_history=history,
                rag_context=rag_results,
                tool_results=tool_results,
                user_context=context
            )
            
            # Step 6: Get LLM response
            llm_response = await self.llm.generate(
                prompt=prompt,
                temperature=0.7,
                max_tokens=1000
            )
            
            # Step 7: Store in memory
            await self.memory.add_message(session_id, "user", message)
            await self.memory.add_message(session_id, "assistant", llm_response)
            await self.memory.update_user_context(user_id, context or {})
            
            # Step 8: Format response
            response = {
                "message": llm_response,
                "sources": [{"text": doc.text, "metadata": doc.metadata} for doc in rag_results],
                "tools_used": tools_used,
                "metadata": {
                    "intent": intent,
                    "session_id": session_id,
                    "timestamp": self._get_timestamp()
                }
            }
            
            return response
            
        except Exception as e:
            logger.error(f"Error in orchestrator: {str(e)}")
            raise
    
    async def _analyze_intent(self, message: str) -> Dict[str, Any]:
        """
        Analyze user intent to determine which components to use.
        Uses lightweight LLM call for intent classification.
        """
        intent_prompt = self.prompts.get_intent_prompt(message)
        
        intent_response = await self.llm.generate(
            prompt=intent_prompt,
            temperature=0.3,
            max_tokens=200
        )
        
        try:
            intent = json.loads(intent_response)
        except json.JSONDecodeError:
            # Fallback to default intent
            intent = {
                "needs_knowledge": True,
                "tools": [],
                "category": "general"
            }
        
        return intent
    
    def _extract_tool_params(
        self,
        message: str,
        tool_name: str,
        context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Extract parameters for tool execution from message and context.
        """
        # This would use NER or LLM to extract structured params
        # For now, return basic extraction
        params = context.copy() if context else {}
        
        # Tool-specific param extraction
        if tool_name == "mortgage_calculator":
            # Extract price, down payment, etc.
            pass
        elif tool_name == "property_search":
            # Extract location, price range, etc.
            pass
        
        return params
    
    async def execute_tool(self, tool_name: str, parameters: Dict[str, Any]) -> Any:
        """Direct tool execution (for API endpoints)."""
        return await self.tools.execute(tool_name, parameters)
    
    async def get_conversation_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Retrieve conversation history."""
        return await self.memory.get_history(session_id)
    
    async def clear_conversation(self, session_id: str):
        """Clear conversation history."""
        await self.memory.clear_history(session_id)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp."""
        from datetime import datetime
        return datetime.utcnow().isoformat()
