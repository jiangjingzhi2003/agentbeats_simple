# test_math_agent.py
import asyncio
import pytest

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel
from agent import MathAgent  # replace with actual module path

@pytest.mark.asyncio
async def test_math_agent_addition():
    agent = MathAgent()

    # Run the agent on a simple math query
    context_id = "test-thread-1"
    query = "What is 2 + 3?"

    chunks = []
    async for chunk in agent.stream(query, context_id):
        chunks.append(chunk)

    # Last chunk should be the final response
    final = chunks[-1]

    # Assertions
    assert final["is_task_complete"] is True
    assert final["require_user_input"] is False
    assert final["content"].strip() == "5"   # Expecting numeric answer
