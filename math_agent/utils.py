import io, base64, mimetypes
from typing import Any, Optional, Literal
from PIL import Image

import base64, io, hashlib, mimetypes, logging
from PIL import Image

from a2a.server.agent_execution import AgentExecutor, RequestContext



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def to_data_uri_or_url(img: Any) -> str:
    """Accepts local path, http(s) URL, bytes, or PIL.Image and returns a URL or data: URI."""
    if isinstance(img, str) and img.lower().startswith(("http://", "https://")):
        return img  # pass URLs through directly

    if isinstance(img, str):  # local path
        with open(img, "rb") as f:
            raw = f.read()
        mime, _ = mimetypes.guess_type(img)
        mime = mime or "image/jpeg"
        b64 = base64.b64encode(raw).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    if isinstance(img, (bytes, bytearray)):
        pil = Image.open(io.BytesIO(img))
        fmt = (pil.format or "JPEG").lower()
        mime = f"image/{'jpeg' if fmt == 'jpg' else fmt}"
        b64 = base64.b64encode(bytes(img)).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    if isinstance(img, Image.Image):
        buf = io.BytesIO()
        fmt = (img.format or "PNG").upper()
        img.save(buf, format=fmt)
        raw = buf.getvalue()
        mime = f"image/{'jpeg' if fmt.lower()=='jpg' else fmt.lower()}"
        b64 = base64.b64encode(raw).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    raise TypeError("image_classification: img must be path, URL, bytes, or PIL.Image")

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
                parts.append({"type": "image_url", "image_url": {"url": data_uri}})
            except Exception as e:
                logger.warning("Skipping non-image FilePart: %s", e)

    if not parts:
        logger.warning("No usable parts found in RequestContext (no text or images).")

    return parts

import base64, io, re
from PIL import Image

def validate_data_uri(data_uri: str) -> bool:
    """
    Validate that a data URI is well-formed and contains decodable image bytes.
    Returns True if valid, raises ValueError otherwise.
    """
    if not isinstance(data_uri, str) or not data_uri.startswith("data:image/"):
        raise ValueError("Not a valid data:image/...;base64 string")

    # Extract the base64 part after ";base64,"
    match = re.match(r"^data:image/[^;]+;base64,(.+)$", data_uri)
    if not match:
        raise ValueError("Missing ;base64, segment in data URI")

    b64_data = match.group(1)

    try:
        raw = base64.b64decode(b64_data, validate=True)
    except Exception as e:
        raise ValueError(f"Invalid base64 encoding: {e}") from e

    try:
        # Try to parse as an image
        img = Image.open(io.BytesIO(raw))
        img.verify()   # check header and basic structure
    except Exception as e:
        raise ValueError(f"Base64 data is not a valid image: {e}") from e

    return True

def save_data_uri(data_uri: str, out_path: str) -> str:
    """
    Decode a data:image/...;base64 string and save as an image file.
    Returns the output path.
    """
    match = re.match(r"^data:image/([^;]+);base64,(.+)$", data_uri)
    if not match:
        raise ValueError("Not a valid data URI")

    fmt, b64_data = match.groups()
    raw = base64.b64decode(b64_data)

    img = Image.open(io.BytesIO(raw))
    img.save(out_path, format=fmt.upper())   # e.g. "PNG", "JPEG"
    return out_path


# class _ImageClass(BaseModel):
#     # Default label space; can be overridden per-call
#     label: str
#     confidence: float = Field(ge=0.0, le=1.0)
#     reasoning: str

# @tool
# def image_classification(
#     user_query: str,
#     img: Any,
#     labels: Optional[list[str]] = None,
# ) -> str:
#     """
#     Classify an image into one of the provided labels.
#     Returns JSON string with fields: label, confidence, reasoning.
#     """
#     # If this tool is called by an agent, avoid printing giant base64—log a short prefix if you must.
#     # print("user_query:", user_query)
#     print('use image classification')

#     data = to_data_uri_or_url(img)
#     label_set = labels or ["cat", "dog"]

#     sys = SystemMessage(
#         content=(
#             "You are an image classifier. Choose exactly one label from the allowed set. "
#             "If uncertain, pick the most likely. Output valid JSON with keys: "
#             "label (string), confidence (0..1), reasoning (brief)."
#         )
#     )

#     # Use user_query as hint (optional), then supply labels and the image
#     user = HumanMessage(
#         content=[
#             {"type": "text", "text": (user_query or "").strip()},
#             {"type": "text", "text": f"Allowed labels: {label_set}. Return JSON only."},
#             {"type": "image_url", "image_url": {"url": data}},
#         ]
#     )

#     structured = _VISION.with_structured_output(_ImageClass)
#     result: _ImageClass = structured.invoke([sys, user])
#     return result.model_dump_json(indent=2)