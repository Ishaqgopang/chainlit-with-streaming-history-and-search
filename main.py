import os, asyncio
from agents import Agent, Runner, RunConfig, OpenAIChatCompletionsModel, AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key= api_key,
    base_url= "https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model= "gemini-2.0-flash-exp",
    openai_client= external_client
)

config = RunConfig(
    model_provider = external_client,
    model= model,
    tracing_disabled= True
    
)

async def main():
    agent = Agent(
        name = "Assistant",
        instructions= "Your aar a helpful assistanat."
    )
    result = Runner.run(
        agent, "Hello, how are you?", run_config= config
    )
    print(result.final_output)

asyncio.run(main())