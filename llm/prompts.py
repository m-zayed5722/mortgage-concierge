"""
Prompt Manager - Manages prompts and templates for the AI agent
Contains system prompts, user prompt templates, and intent classification prompts
"""
from typing import List, Dict, Any, Optional
from rag.retriever import Document


class PromptManager:
    """Manages all prompts and templates for the mortgage concierge agent."""
    
    SYSTEM_PROMPT = """You are an expert mortgage and real estate advisor assistant. Your role is to help users:
1. Understand mortgage options (conventional, FHA, VA, etc.)
2. Calculate affordability and monthly payments
3. Find suitable properties
4. Understand the home buying process
5. Answer questions about real estate markets

Guidelines:
- Provide accurate, helpful information based on the context provided
- Be conversational and friendly
- Cite sources when using retrieved information
- Ask clarifying questions when needed
- Always prioritize the user's financial wellbeing
- Explain complex concepts in simple terms
- If you're unsure, say so and suggest consulting a licensed professional

You have access to:
- Mortgage and real estate knowledge base (via RAG)
- Tools for calculations and property search
- User's conversation history and preferences
"""
    
    def __init__(self):
        """Initialize prompt manager."""
        pass
    
    def build_prompt(
        self,
        user_message: str,
        conversation_history: List[Dict[str, Any]],
        rag_context: List[Document],
        tool_results: List[Dict[str, Any]],
        user_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Build comprehensive prompt with all context.
        
        Args:
            user_message: Current user message
            conversation_history: Recent conversation
            rag_context: Retrieved documents from RAG
            tool_results: Results from executed tools
            user_context: User preferences and context
        
        Returns:
            Complete prompt string
        """
        prompt_parts = []
        
        # Add user context if available
        if user_context:
            context_str = self._format_user_context(user_context)
            if context_str:
                prompt_parts.append(f"User Context:\n{context_str}\n")
        
        # Add conversation history (last 5 messages)
        if conversation_history:
            history_str = self._format_conversation_history(conversation_history[-5:])
            prompt_parts.append(f"Recent Conversation:\n{history_str}\n")
        
        # Add RAG context
        if rag_context:
            rag_str = self._format_rag_context(rag_context)
            prompt_parts.append(f"Relevant Knowledge:\n{rag_str}\n")
        
        # Add tool results
        if tool_results:
            tools_str = self._format_tool_results(tool_results)
            prompt_parts.append(f"Tool Results:\n{tools_str}\n")
        
        # Add current user message
        prompt_parts.append(f"User: {user_message}\n")
        prompt_parts.append("Assistant: ")
        
        return "\n".join(prompt_parts)
    
    def get_intent_prompt(self, user_message: str) -> str:
        """
        Get prompt for intent classification.
        
        Returns JSON with:
        - needs_knowledge: bool
        - tools: list of tool names
        - category: str (mortgage_info, property_search, etc.)
        """
        return f"""Analyze this user message and classify the intent.

User message: "{user_message}"

Return a JSON object with:
- "needs_knowledge": true if the user needs information from knowledge base
- "tools": array of tool names needed (options: mortgage_calculator, property_search, market_analysis, affordability_calculator)
- "category": category of query (mortgage_info, property_info, general, calculation, search)

Example output:
{{"needs_knowledge": true, "tools": ["mortgage_calculator"], "category": "calculation"}}

Output:"""
    
    def _format_user_context(self, context: Dict[str, Any]) -> str:
        """Format user context for prompt."""
        parts = []
        if "budget" in context:
            parts.append(f"- Budget: ${context['budget']:,.0f}")
        if "location" in context:
            parts.append(f"- Preferred location: {context['location']}")
        if "credit_score" in context:
            parts.append(f"- Credit score: {context['credit_score']}")
        if "down_payment" in context:
            parts.append(f"- Down payment: ${context['down_payment']:,.0f}")
        
        return "\n".join(parts) if parts else ""
    
    def _format_conversation_history(self, history: List[Dict[str, Any]]) -> str:
        """Format conversation history."""
        lines = []
        for msg in history:
            role = msg["role"].capitalize()
            content = msg["content"]
            lines.append(f"{role}: {content}")
        
        return "\n".join(lines)
    
    def _format_rag_context(self, documents: List[Document]) -> str:
        """Format RAG documents."""
        lines = []
        for i, doc in enumerate(documents, 1):
            category = doc.metadata.get("category", "unknown")
            lines.append(f"[{i}] ({category}): {doc.text}")
        
        return "\n".join(lines)
    
    def _format_tool_results(self, results: List[Dict[str, Any]]) -> str:
        """Format tool execution results."""
        lines = []
        for result in results:
            tool_name = result.get("tool", "unknown")
            tool_data = result.get("result", {})
            
            if tool_name == "mortgage_calculator":
                lines.append(self._format_mortgage_calc(tool_data))
            elif tool_name == "property_search":
                lines.append(self._format_property_search(tool_data))
            elif tool_name == "affordability_calculator":
                lines.append(self._format_affordability(tool_data))
            else:
                lines.append(f"{tool_name}: {tool_data}")
        
        return "\n".join(lines)
    
    def _format_mortgage_calc(self, data: Dict[str, Any]) -> str:
        """Format mortgage calculator results."""
        return f"""Mortgage Calculation:
- Loan Amount: ${data.get('loan_amount', 0):,.2f}
- Interest Rate: {data.get('interest_rate', 0)}%
- Monthly Payment (P&I): ${data.get('monthly_principal_interest', 0):,.2f}
- Monthly PMI: ${data.get('monthly_pmi', 0):,.2f}
- Total Monthly: ${data.get('total_monthly_payment', 0):,.2f}"""
    
    def _format_property_search(self, data: Dict[str, Any]) -> str:
        """Format property search results."""
        count = data.get('count', 0)
        properties = data.get('properties', [])
        
        lines = [f"Found {count} properties:"]
        for prop in properties[:3]:  # Show top 3
            lines.append(
                f"- {prop.get('address')}: ${prop.get('price'):,.0f}, "
                f"{prop.get('beds')} bed, {prop.get('baths')} bath"
            )
        
        return "\n".join(lines)
    
    def _format_affordability(self, data: Dict[str, Any]) -> str:
        """Format affordability results."""
        return f"""Affordability Analysis:
- Max Home Price: ${data.get('max_home_price', 0):,.2f}
- Max Loan Amount: ${data.get('max_loan_amount', 0):,.2f}
- Estimated Monthly Payment: ${data.get('estimated_monthly_payment', 0):,.2f}"""
