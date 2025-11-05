import os
import chainlit as cl
from typing import List
from dotenv import load_dotenv, find_dotenv

# OpenAI Agents SDK imports
from agents import (
    Agent,
    Runner,
    RunConfig,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    function_tool
)
from openai.types.responses import ResponseTextDeltaEvent

# Tavily client
from tavily import TavilyClient

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv(find_dotenv())
gemini_api_key = os.getenv("GEMINI_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

# -----------------------------
# Initialize Tavily
# -----------------------------
client = TavilyClient(api_key=tavily_api_key)


# -----------------------------
# Define Tavily Tools
# -----------------------------
@function_tool
def tavily_search(query: str, max_results: int = 5) -> str:
    """
    Perform a web search using Tavily and return summarized results.
    """
    results = client.search(query=query, max_results=max_results, include_answer=True)
    answer = results.get("answer", "")
    items = "\n".join([f"- {r['title']} ({r['url']})" for r in results.get("results", [])])
    return f"Answer: {answer}\n\nSources:\n{items}"


@function_tool
def tavily_extract(urls: List[str]) -> str:
    """
    Extract readable content from one or more URLs using Tavily.
    """
    data = client.extract(urls=urls)
    texts = []
    for item in data.get("results", []):
        title = item.get("title", "No title")
        content = item.get("text", "")[:1000]  # limit to 1000 chars
        texts.append(f"{title}\n{content}\n")
    return "\n\n".join(texts)


# -----------------------------
# Initialize Gemini (OpenAI-Compatible)
# -----------------------------
provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)

config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True,
    
)


# -----------------------------
# Define the Agent
# -----------------------------
agent = Agent(
    name="Assistant",
    instructions="You are a helpful AI assistant.You must must use the tool.",
    tools=[tavily_search, tavily_extract],
    
    
)


# -----------------------------
# Chainlit Handlers
# -----------------------------
@cl.on_chat_start
async def start_chat():
    cl.user_session.set("history", [])
    await cl.Message(content="Hello! How can I assist you today?").send()


@cl.on_message
async def handle_message(message: cl.Message):
    history = cl.user_session.get("history")
    msg = cl.Message(content="")
    await msg.send()

    # Add user message
    history.append({"role": "user", "content": message.content})

    # Run the agent
    result = Runner.run_streamed(
        starting_agent=agent,
        input=history,
        run_config=config,
    )

    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
            print(event.data.delta, end="", flush=True)
            await msg.stream_token(event.data.delta)

    # Add assistant response to history
    history.append({"role": "assistant", "content": result.final_output})
    cl.user_session.set("history", history)
