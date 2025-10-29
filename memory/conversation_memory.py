"""
Conversation Memory - Manages conversation history and user context
Stores conversations in-memory with optional Redis backend for persistence
"""
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import defaultdict
import json

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages conversation history and user preferences.
    Supports both in-memory and Redis storage.
    """
    
    def __init__(self, use_redis: bool = False):
        """
        Initialize memory system.
        
        Args:
            use_redis: Whether to use Redis for persistent storage
        """
        self.use_redis = use_redis
        
        # In-memory storage
        self.conversations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.user_contexts: Dict[str, Dict[str, Any]] = {}
        
        # Redis client (optional)
        self.redis_client = None
        if use_redis:
            try:
                import redis
                from config import settings
                self.redis_client = redis.from_url(settings.redis_url)
                logger.info("Connected to Redis for persistent storage")
            except Exception as e:
                logger.warning(f"Failed to connect to Redis: {e}. Using in-memory storage.")
                self.use_redis = False
        
        logger.info("Conversation Memory initialized")
    
    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Add a message to conversation history.
        
        Args:
            session_id: Conversation session ID
            role: Message role ('user' or 'assistant')
            content: Message content
            metadata: Additional metadata
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {}
        }
        
        # Store in memory
        self.conversations[session_id].append(message)
        
        # Store in Redis if enabled
        if self.use_redis and self.redis_client:
            try:
                key = f"conversation:{session_id}"
                self.redis_client.rpush(key, json.dumps(message))
                self.redis_client.expire(key, 86400 * 7)  # 7 days TTL
            except Exception as e:
                logger.error(f"Error storing message in Redis: {e}")
    
    async def get_history(
        self,
        session_id: str,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve conversation history for a session.
        
        Args:
            session_id: Conversation session ID
            limit: Maximum number of messages to return (most recent)
        
        Returns:
            List of messages in chronological order
        """
        # Try Redis first
        if self.use_redis and self.redis_client:
            try:
                key = f"conversation:{session_id}"
                messages = self.redis_client.lrange(key, 0, -1)
                history = [json.loads(msg) for msg in messages]
                
                if limit:
                    history = history[-limit:]
                
                return history
            except Exception as e:
                logger.error(f"Error retrieving from Redis: {e}")
        
        # Fallback to in-memory
        history = self.conversations.get(session_id, [])
        
        if limit:
            history = history[-limit:]
        
        return history
    
    async def get_recent_context(
        self,
        session_id: str,
        num_messages: int = 10
    ) -> str:
        """
        Get recent conversation as formatted context string.
        
        Args:
            session_id: Conversation session ID
            num_messages: Number of recent messages to include
        
        Returns:
            Formatted conversation context
        """
        history = await self.get_history(session_id, limit=num_messages)
        
        context_parts = []
        for msg in history:
            role = msg["role"].capitalize()
            content = msg["content"]
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    async def clear_history(self, session_id: str):
        """Clear conversation history for a session."""
        # Clear from memory
        if session_id in self.conversations:
            del self.conversations[session_id]
        
        # Clear from Redis
        if self.use_redis and self.redis_client:
            try:
                key = f"conversation:{session_id}"
                self.redis_client.delete(key)
            except Exception as e:
                logger.error(f"Error clearing Redis history: {e}")
        
        logger.info(f"Cleared conversation history for session {session_id}")
    
    async def update_user_context(
        self,
        user_id: str,
        context: Dict[str, Any]
    ):
        """
        Update user-specific context (preferences, budget, location, etc.).
        
        Args:
            user_id: User identifier
            context: Context data to update
        """
        if user_id not in self.user_contexts:
            self.user_contexts[user_id] = {}
        
        self.user_contexts[user_id].update(context)
        
        # Store in Redis if enabled
        if self.use_redis and self.redis_client:
            try:
                key = f"user_context:{user_id}"
                self.redis_client.set(key, json.dumps(self.user_contexts[user_id]))
                self.redis_client.expire(key, 86400 * 30)  # 30 days TTL
            except Exception as e:
                logger.error(f"Error storing user context in Redis: {e}")
    
    async def get_user_context(self, user_id: str) -> Dict[str, Any]:
        """
        Retrieve user-specific context.
        
        Args:
            user_id: User identifier
        
        Returns:
            User context dictionary
        """
        # Try Redis first
        if self.use_redis and self.redis_client:
            try:
                key = f"user_context:{user_id}"
                context_json = self.redis_client.get(key)
                if context_json:
                    return json.loads(context_json)
            except Exception as e:
                logger.error(f"Error retrieving user context from Redis: {e}")
        
        # Fallback to in-memory
        return self.user_contexts.get(user_id, {})
    
    async def summarize_long_conversation(
        self,
        session_id: str,
        max_messages: int = 50
    ) -> Optional[str]:
        """
        Summarize long conversations to maintain context window.
        
        Args:
            session_id: Conversation session ID
            max_messages: Threshold for triggering summarization
        
        Returns:
            Summary text or None if not needed
        """
        history = await self.get_history(session_id)
        
        if len(history) < max_messages:
            return None
        
        # This would use LLM to create summary
        # For now, return placeholder
        return f"Previous conversation covered property search and mortgage options (Summary of {len(history)} messages)."
    
    def get_conversation_count(self) -> int:
        """Get total number of active conversations."""
        return len(self.conversations)
    
    def get_user_count(self) -> int:
        """Get total number of users with context."""
        return len(self.user_contexts)
