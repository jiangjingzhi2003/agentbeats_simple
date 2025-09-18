import logging
import os
import sys

import click
import httpx
import uvicorn

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
)
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
)
from dotenv import load_dotenv

from agent import MathAgent
from agent_exeutor import MathAgentExecutor
from starlette.middleware.cors import CORSMiddleware


load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MissingAPIKeyError(Exception):
    """Exception for missing API key."""


@click.command()
@click.option('--host', 'host', default='localhost')
@click.option('--port', 'port', default=3000)
def main(host, port):
    """Starts the Currency Agent server."""
    try:
        if not os.getenv('OPENAI_API_KEY'):
            raise MissingAPIKeyError(
                'OPENAI_API_KEY environment variable is not set. '
                'Please set it to your OpenAI API key.'
            )

        capabilities = AgentCapabilities(streaming=True, push_notifications=True)
        skill_math = AgentSkill(
            id='do_math',
            name='Math Solver',
            description='helps to solve elementary math questions',
            tags=['math', 'calculation', 'arithmetic'],
            examples=['What is 2 + 2?', 'Calculate 5 * 6', 'What is 12 / 4?'],
        )

        skill_hashing = AgentSkill(
            id='hashing',
            name='Hashing (SHA512 & MD5)',
            description=(
                'Computes cryptographic hashes using tools. Supports SHA-512 and MD5, '
                'and can chain multiple operations, passing each result to the next.'
            ),
            tags=['hash', 'sha512', 'md5', 'crypto', 'tools'],
            examples=[
                'SHA512 of "hello"',
                'MD5 of "abc123"',
                ('Execute a sequence on "hello": sha512 → md5 → md5 → md5 → md5 → sha512; '
                'return the final hash'),
            ],
        )

        # Code Generation skill
        skill_codegen = AgentSkill(
            id="code_generation",
            name="Code Generator & Executor",
            description="Generates Python scripts for user-defined problems and executes them. Returns only the final output or artifact path.",
            tags=["code", "generation", "python", "execution", "tools"],
            examples=[
                "Generate a Python script to sort a list of numbers",
                "Write and run a script to calculate Fibonacci numbers up to 20",
                "Create a script that fetches weather data from an API",
            ],
        )

        # Image Classification skill
        skill_image_classification = AgentSkill(
            id="image_classification",
            name="Image Classifier",
            description=(
                "Classifies an input image into a closed set of labels using a vision LLM. "
                "Accepts path/URL/bytes/PIL.Image and returns JSON {label, confidence, reasoning}. "
                "Supports custom label sets via the 'labels' argument."
            ),
            tags=["vision", "image", "classification", "labels", "json", "tools"],
            examples=[
                "Classify this image: https://example.com/cat.jpg (labels: ['cat','dog','car','other'])",
                "Classify /data/leaves/leaf.png into ['maple','oak','pine','other']",
                "Given a product photo URL, identify category from ['sneaker','boot','sandal','other']",
                "Classify ./images/street.jpg with labels ['sedan','SUV','truck','other']",
                "Identify the animal in bytes payload with labels ['cat','dog','fox','other']",
            ],
        )


        agent_card = AgentCard(
            name='Agent',
            description=('Helps with vairous tasks including math calculations and hashing, '
            'and generates/executess Python code to solve problems.'),
            url=f'http://{host}:{port}/',
            version='1.3.0',
            default_input_modes=MathAgent.SUPPORTED_CONTENT_TYPES,
            default_output_modes=MathAgent.SUPPORTED_CONTENT_TYPES,
            capabilities=capabilities,
            skills=[skill_math, skill_hashing, skill_codegen, skill_image_classification],
        )


        # --8<-- [start:DefaultRequestHandler]
        httpx_client = httpx.AsyncClient()
        push_config_store = InMemoryPushNotificationConfigStore()
        push_sender = BasePushNotificationSender(httpx_client=httpx_client,
                        config_store=push_config_store)
        request_handler = DefaultRequestHandler(
            agent_executor=MathAgentExecutor(),
            task_store=InMemoryTaskStore(),
            push_config_store=push_config_store,
            push_sender= push_sender
        )
        server = A2AStarletteApplication(
            agent_card=agent_card, http_handler=request_handler
        )

        app = server.build()

        # 🔐 CORS: allow your web UI origin to read the Agent Card + JSON-RPC
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["https://ape.llm.phd"],   # or ["*"] for local dev only
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],  # or tighten: ["Content-Type", "X-API-Key", "Authorization"]
            expose_headers=["Content-Type"],
        )

        # ✅ Graceful cleanup: close the shared httpx client on shutdown
        @app.on_event("shutdown")
        async def _close_httpx():
            await httpx_client.aclose()

        uvicorn.run(app, host=host, port=port, log_level="info")
        # --8<-- [end:DefaultRequestHandler]

    except MissingAPIKeyError as e:
        logger.error(f'Error: {e}')
        sys.exit(1)
    except Exception as e:
        logger.error(f'An error occurred during server startup: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()