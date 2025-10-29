"""
LLM Client - Handles interactions with language models (OpenAI, Anthropic)
Provides unified interface for different LLM providers
"""
import logging
from typing import Optional, Dict, Any, List
import openai
from anthropic import Anthropic

from config import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Unified client for interacting with LLMs.
    Supports OpenAI and Anthropic models.
    """
    
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize LLM client.
        
        Args:
            provider: LLM provider ('openai' or 'anthropic')
            model: Model name
        """
        self.provider = provider or settings.default_llm_provider
        self.model = model or settings.default_model
        
        # Initialize clients
        if self.provider == "openai":
            openai.api_key = settings.openai_api_key
            self.client = openai
        elif self.provider == "anthropic":
            self.client = Anthropic(api_key=settings.anthropic_api_key)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        
        logger.info(f"LLM Client initialized with {self.provider} ({self.model})")
    
    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        system_message: Optional[str] = None
    ) -> str:
        """
        Generate text using the configured LLM.
        
        Args:
            prompt: User prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_message: System message (optional)
        
        Returns:
            Generated text
        """
        try:
            if self.provider == "openai":
                return await self._generate_openai(
                    prompt, temperature, max_tokens, system_message
                )
            elif self.provider == "anthropic":
                return await self._generate_anthropic(
                    prompt, temperature, max_tokens, system_message
                )
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            raise
    
    async def _generate_openai(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        system_message: Optional[str]
    ) -> str:
        """Generate using OpenAI API."""
        messages = []
        
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        messages.append({"role": "user", "content": prompt})
        
        response = await openai.ChatCompletion.acreate(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content
    
    async def _generate_anthropic(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        system_message: Optional[str]
    ) -> str:
        """Generate using Anthropic API."""
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_message or "",
            messages=[{"role": "user", "content": prompt}]
        )
        
        return response.content[0].text
    
    async def generate_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        temperature: float = 0.3
    ) -> Dict[str, Any]:
        """
        Generate structured output (JSON) using function calling.
        
        Args:
            prompt: User prompt
            schema: JSON schema for output
            temperature: Sampling temperature
        
        Returns:
            Structured data matching schema
        """
        try:
            if self.provider == "openai":
                response = await openai.ChatCompletion.acreate(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    functions=[{
                        "name": "structured_output",
                        "description": "Output structured data",
                        "parameters": schema
                    }],
                    function_call={"name": "structured_output"},
                    temperature=temperature
                )
                
                import json
                return json.loads(
                    response.choices[0].message.function_call.arguments
                )
            else:
                # Fallback for non-OpenAI providers
                response = await self.generate(prompt, temperature)
                import json
                return json.loads(response)
                
        except Exception as e:
            logger.error(f"Error generating structured output: {str(e)}")
            raise
