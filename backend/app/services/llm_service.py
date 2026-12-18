"""LLM Service - Abstraction layer for GPT/Gemini/Local LLM."""
import json
import logging
from typing import Optional, Dict, Any
from app.core.config import settings

logger = logging.getLogger(__name__)


class LLMService:
    """Configurable LLM abstraction supporting OpenAI, Gemini, and local LLMs."""

    def __init__(self):
        self.provider = settings.LLM_PROVIDER

    async def generate(self, prompt: str, system_prompt: Optional[str] = None,
                       temperature: float = 0.3, max_tokens: int = 2000) -> str:
        """Generate text using configured LLM provider."""
        try:
            if self.provider == "openai" and settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("your-"):
                return await self._generate_openai(prompt, system_prompt, temperature, max_tokens)
            elif self.provider == "gemini" and settings.GEMINI_API_KEY and not settings.GEMINI_API_KEY.startswith("your-"):
                return await self._generate_gemini(prompt, system_prompt, temperature, max_tokens)
            elif self.provider == "local" and settings.LOCAL_LLM_URL:
                return await self._generate_local(prompt, system_prompt, temperature, max_tokens)
            else:
                return "{}"
        except Exception as e:
            logger.warning(f"LLM generation failed ({self.provider}): {e}. No generated result.")
            return "{}"

    async def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Generate JSON response from LLM."""
        full_prompt = f"{prompt}\n\nRespond ONLY with valid JSON, no markdown formatting."
        response = await self.generate(full_prompt, system_prompt)
        # Clean response
        response = response.strip()
        if response.startswith("```"):
            lines = response.split("\n")
            response = "\n".join(lines[1:-1])
        try:
            result = json.loads(response)
            return result if isinstance(result, dict) else {}
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse LLM JSON response: {response[:200]}")
            return {}

    async def _generate_openai(self, prompt: str, system_prompt: Optional[str],
                                temperature: float, max_tokens: int) -> str:
        import openai
        client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    async def _generate_gemini(self, prompt: str, system_prompt: Optional[str],
                                temperature: float, max_tokens: int) -> str:
        import google.generativeai as genai
        genai.configure(api_key=settings.GEMINI_API_KEY)
        model = genai.GenerativeModel(settings.GEMINI_MODEL)
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        response = await model.generate_content_async(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
        )
        return response.text

    async def _generate_local(self, prompt: str, system_prompt: Optional[str],
                               temperature: float, max_tokens: int) -> str:
        import httpx
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"{settings.LOCAL_LLM_URL}/api/chat",
                json={
                    "model": settings.LOCAL_LLM_MODEL,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens}
                }
            )
            return response.json()["message"]["content"]


llm_service = LLMService()
