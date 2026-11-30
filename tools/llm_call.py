import asyncio

from autogen_core.models import UserMessage


async def ask_llm_async(client, prompt: str) -> str:
    result = await client.create(messages=[UserMessage(content=prompt, source="user")])
    return result.content


def ask_llm(client, prompt: str) -> str:
    async def _run() -> str:
        try:
            return await ask_llm_async(client, prompt)
        finally:
            await client.close()

    return asyncio.run(_run())
