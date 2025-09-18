import base64, io, hashlib, mimetypes, logging
from PIL import Image

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    InternalError,
    InvalidParamsError,
    Part,
    TaskState,
    TextPart,
    UnsupportedOperationError,
)
from a2a.utils import (
    new_agent_text_message,
    new_task,
)
from a2a.utils.errors import ServerError

from agent import MathAgent
from utils import *


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _bytes_to_data_uri(raw: bytes) -> str:
    """Detect image format and return a data URI suitable for OpenAI/LangChain."""
    img = Image.open(io.BytesIO(raw))
    fmt = (img.format or "PNG").lower()
    mime = f"image/{'jpeg' if fmt == 'jpg' else fmt}"
    b64 = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _maybe_decode_bytes_field(x) -> bytes:
    """
    Your FilePart dump shows FileWithBytes(bytes='<base64...>').
    If it's base64 text, decode; if it's already bytes, pass through.
    """
    if isinstance(x, (bytes, bytearray)):
        return bytes(x)
    if isinstance(x, str):
        try:
            return base64.b64decode(x, validate=True)
        except Exception:
            # Not base64; last resort treat as UTF-8 text bytes
            return x.encode("utf-8", errors="ignore")
    # Fallback for other buffer-like values
    return bytes(x)


def build_user_parts_from_context(context: RequestContext):
    """
    Produce OpenAI-style multimodal parts from RequestContext:
    [
      {"type":"text","text": "..."},
      {"type":"image_url","image_url":{"url":"data:image/...;base64,..." }}
    ]
    Also prints safe logs for visibility.
    """
    parts = []

    # 1) Prefer the framework's text accessor; fall back to scanning message.parts
    text = None
    try:
        text = context.get_user_input()
    except Exception:
        text = None

    if not text:
        msg = getattr(context, "message", None)
        if msg and getattr(msg, "parts", None):
            for p in msg.parts:
                root = getattr(p, "root", None)
                # TextPart has attribute 'text'
                txt = getattr(root, "text", None)
                if isinstance(txt, str) and txt.strip():
                    text = txt
                    break

    if text:
        logger.info("[TEXT] %r", text[:160])
        parts.append({"type": "text", "text": text})

    # 2) Gather any image bytes from FilePart (FileWithBytes.bytes/content/data)
    msg = getattr(context, "message", None)
    if msg and getattr(msg, "parts", None):
        for p in msg.parts:
            root = getattr(p, "root", None)
            if root is None:
                continue

            # Heuristics: a FilePart typically has 'file' with possible .bytes/.content/.data
            file_obj = getattr(root, "file", None)
            if file_obj is None:
                continue

            raw = None
            for attr in ("bytes", "content", "data"):
                if hasattr(file_obj, attr):
                    raw = getattr(file_obj, attr)
                    if raw is not None:
                        break

            if raw is None:
                continue

            try:
                raw_bytes = _maybe_decode_bytes_field(raw)
                if not raw_bytes:
                    continue
                data_uri = _bytes_to_data_uri(raw_bytes)
                sig = hashlib.sha256(raw_bytes).hexdigest()[:12]
                logger.info("[IMAGE] bytes=%d sha256=%s", len(raw_bytes), sig)
                uri = _bytes_to_data_uri(raw_bytes)
                save_data_uri(uri, out_path='dog.png')

                parts.append({"type": "image_url", "image_url": {"url": data_uri}})
            except Exception as e:
                logger.warning("Skipping non-image FilePart: %s", e)

    if not parts:
        logger.warning("No usable parts found in RequestContext (no text or images).")

    return parts

class MathAgentExecutor(AgentExecutor):
    """Currency Conversion AgentExecutor Example."""

    def __init__(self):
        self.agent = MathAgent()

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        error = self._validate_request(context)
        if error:
            raise ServerError(error=InvalidParamsError())

        user_parts = build_user_parts_from_context(context)
        
        query = context.get_user_input()
        task = context.current_task
        if not task:
            task = new_task(context.message)  # type: ignore
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)

        try:
            async for item in self.agent.stream(query, task.context_id, user_parts=user_parts):
                is_task_complete = item['is_task_complete']
                require_user_input = item['require_user_input']

                print(item)
                if is_task_complete:
                    await updater.update_status(
                        TaskState.completed,
                        new_agent_text_message(item['content'], task.context_id, task.id),
                        final=True,
                    )
                    return  # <- DO NOT call complete() after this

                if not is_task_complete and not require_user_input:
                    await updater.update_status(
                        TaskState.working,
                        new_agent_text_message(
                            item['content'],
                            task.context_id,
                            task.id,
                        ),
                    )
                elif require_user_input:
                    await updater.update_status(
                        TaskState.input_required,
                        new_agent_text_message(
                            item['content'],
                            task.context_id,
                            task.id,
                        ),
                        final=True,
                    )
                    break
                else:
                    print(type(item['content']))
                    await updater.add_artifact(
                        [Part(root=TextPart(text=item['content']))],
                        name='conversion_result',
                    )
                    await updater.complete()
                    break

        except Exception as e:
            logger.error(f'An error occurred while streaming the response: {e}')
            raise ServerError(error=InternalError()) from e

    def _validate_request(self, context: RequestContext) -> bool:
        return False

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        raise ServerError(error=UnsupportedOperationError())