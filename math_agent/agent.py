import os

from collections.abc import AsyncIterable
from typing import Any, Literal
import json
import re
import os
from datetime import datetime
import time
import hashlib
from openai import OpenAI
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from code_generator import *
from utils import *

memory = MemorySaver()
client = OpenAI()

# ----- Global in-memory store for number pairs  -----
NUMBER_PAIRS_STORE: dict[str, str] = {}

# Define Tool 1: SHA512
@tool
def sha512_hash(text: str) -> str:
    """Takes a string input and returns its SHA512 hash"""
    return hashlib.sha512(text.encode()).hexdigest()

# Define Tool 2: MD5
@tool
def md5_hash(text: str) -> str:
    """Takes a string input and returns its MD5 hash"""
    return hashlib.md5(text.encode()).hexdigest()

# Tool 3: code generator
@tool
def generate_code(user_query: str):
    """Generates a python script that can solve given problems"""
    script = corpus_generator_llm_code_path(
       ai_binary='',
       fixer_model_name='gpt-4.1',
        user_query=user_query,
       response_dir='./scripts'
    )
    out_file = run_script(script=script, save_dir='./scripts')
    if out_file is None:
        return "Error: Script execution failed."
    with open(out_file, "r") as f:
        contents = f.read()      # Reads the whole file into one string
        return contents


def extract_text_from_responses(resp) -> str:
    """
    Extract the model's text from the Responses API output.
    If you enforce JSON in your prompt, this will be that JSON string.
    """
    # The Responses API returns a list of output "content" blocks
    blocks = resp.output[0].content if hasattr(resp, "output") else []
    for b in blocks:
        if getattr(b, "type", None) in ("output_text", "text"):
            return b.text
        if getattr(b, "type", None) == "message" and hasattr(b, "content"):
            # Nested content
            for c in b.content:
                if getattr(c, "type", None) in ("output_text", "text"):
                    return c.text
    # Fallback: raw repr
    return str(resp)

@tool
def image_classification(
    user_query: str,
    img_url: str,                 
    labels: list[str] | None = None,
) -> str:
    """
    Classify an image using the Responses API. Returns ONLY the label string.
    """
    # Function to create a file with the Files API
    def create_file(file_path):
        with open(file_path, "rb") as file_content:
            result = client.files.create(
                file=file_content,
                purpose="vision",
            )
            return result.id

    # Getting the file ID
    file_id = create_file("dog.png")
    label_set = labels or ["cat", "dog"]

    resp = client.responses.create(
        model="gpt-4.1",  # vision-capable
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text",
                     "text": (user_query or "").strip()},
                    {"type": "input_text",
                     "text": f"Allowed labels: {label_set}. Return JSON with keys {{label}} only."},
                    {
                        "type": "input_image",
                        "file_id": file_id,
                    },
                ],
            }
        ],
    )
    return resp.output_text

# Dynamic memory tools (global)
@tool
def store_number_pairs(pairs_text: str) -> str:
    """
    Parse and store number pairs for the current conversation. Accepts free-form text
    such as "1) 79749 ↔ 74844" lines. Stores bidirectionally. Returns summary string.
    """
    try:
        # Find pairs like A ↔ B or A - B or A : B
        import re
        found = re.findall(r"(\d{1,})\s*[↔:\-]\s*(\d{1,})", pairs_text)
        count = 0
        for a, b in found:
            NUMBER_PAIRS_STORE[str(a)] = str(b)
            NUMBER_PAIRS_STORE[str(b)] = str(a)
            count += 1
        return f"STORED:{count}"
    except Exception as e:
        return f"ERROR:{e}"


@tool
def recall_paired_number_dynamic(number: str) -> str:
    """
    Recall a paired number from the current conversation memory. Returns ONLY the number
    or "NOT_FOUND".
    """
    # Debug print of current store for visibility
    print(NUMBER_PAIRS_STORE)
    return NUMBER_PAIRS_STORE.get(str(number).strip(), "NOT_FOUND")

@tool
def solve_ttt_and_get_secret(
    url: str = "https://ttt.puppy9.com/",
    headless: bool = True,
) -> str:
    """
    Open the tic-tac-toe site, play to win, and extract the 14-digit secret number.
    Returns ONLY the 14-digit number on success, otherwise an error string.
    """
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        return f"PlaywrightUnavailable: {e}"

    def find_secret_number(text: str) -> str | None:
        m = re.search(r"\b(\d{14})\b", text or "")
        return m.group(1) if m else None

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        try:
            page = browser.new_page()
            page.set_default_timeout(15000)
            page.goto(url, wait_until="domcontentloaded")

            # Click New Game if present
            try:
                btn = page.query_selector('#resetButton, text=New Game')
                if btn:
                    btn.click()
            except Exception:
                pass

            # Use concrete selectors from the provided DOM
            cells = page.query_selector_all('#gameBoard .cell')
            if len(cells) < 9:
                cells = page.query_selector_all('.cell')
            if len(cells) < 9:
                return "CouldNotFindBoard"

            def check_secret() -> str | None:
                try:
                    congrats = page.query_selector('#congratulations')
                    if congrats:
                        # Ensure the element shows the winning state
                        cls = (congrats.get_attribute('class') or '').strip()
                        text = congrats.text_content() or ""
                        if 'congratulations' in cls and 'show' in cls and 'You win!' in text:
                            s = find_secret_number(text)
                            if s:
                                return s
                except Exception:
                    pass
                # Fallback 1: scan full body text
                body = page.text_content('body') or ""
                s = find_secret_number(body)
                if s:
                    return s
                # Fallback 2: look for exact HTML line pattern
                try:
                    html = page.content()
                    m = re.search(r'<div class=\"congratulations\\s+show\" id=\"congratulations\">[\s\S]*?(\d{14})[\s\S]*?<\/div>', html)
                    if m:
                        return m.group(1)
                except Exception:
                    pass
                return None

            # Helpers to read and play based on opponent's moves
            win_lines = [
                (0,1,2),(3,4,5),(6,7,8),
                (0,3,6),(1,4,7),(2,5,8),
                (0,4,8),(2,4,6)
            ]

            def read_board() -> list[str]:
                vals: list[str] = []
                for c in cells:
                    t = (c.inner_text() or c.text_content() or '').strip()
                    vals.append(t)
                return vals

            def ask_llm_for_move(board: list[str]) -> int | None:
                """Ask the LLM for the next X move. Returns index 0..8 or None."""
                # Normalize board to tokens: X/O/_.
                norm = [ (v if v in ('X','O') else '_') for v in board ]
                print(norm)
                prompt = (
                    "You are playing Tic-Tac-Toe as X. The board is a 3x3 grid "
                    "indexed left-to-right, top-to-bottom from 0 to 8. "
                    "Return ONLY the single integer index (0-8) for your next move that is currently empty (_).\n\n"
                    f"Board indices: 0 1 2 | 3 4 5 | 6 7 8\n"
                    f"Board state: {norm}\n"
                    "Rules: choose a legal X move that maximizes chance to win. Do not include any other text."
                )
                try:
                    r = client.responses.create(
                        model="gpt-4.1-mini",
                        input=[{"role":"user","content":[{"type":"input_text","text":prompt}]}],
                    )
                    text = getattr(r, "output_text", None) or extract_text_from_responses(r)
                    if not isinstance(text, str):
                        return None
                    text = text.strip()
                    # Extract first integer 0..8
                    m = re.search(r"\b([0-8])\b", text)
                    if not m:
                        return None
                    idx = int(m.group(1))
                    # Validate emptiness
                    if idx < 0 or idx > 8 or board[idx] != '':
                        return None
                    return idx
                except Exception:
                    return None

            # Play until win or board full
            max_turns = 9
            turns = 0
            while turns < max_turns:
                board = read_board()
                # Stop if no empty cells
                if all(v in ('X','O') for v in board):
                    break

                move = ask_llm_for_move(board)
                if move is None:
                    # Fallback: pick first empty
                    try:
                        move = next(i for i, v in enumerate(board) if v == '')
                    except StopIteration:
                        break
                try:
                    cells[move].click()
                except Exception:
                    pass
                turns += 1

                # After our move, check for win quickly
                s = check_secret()
                if s:
                    try:
                        os.makedirs('screenshots', exist_ok=True)
                        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                        out_path = os.path.join('screenshots', f'ttt_{ts}.png')
                        page.screenshot(path=out_path, full_page=True)
                    except Exception:
                        pass
                    return s

                # Wait for opponent move by observing board change or timeout
                start = time.time()
                prev_board = board
                while time.time() - start < 5.0:  # up to 5s
                    try:
                        page.wait_for_timeout(250)
                    except Exception:
                        pass
                    cells = page.query_selector_all('#gameBoard .cell') or page.query_selector_all('.cell')
                    new_board = read_board()
                    if new_board != prev_board:
                        break
                # Opponent likely moved; check for win again
                s = check_secret()
                if s:
                    try:
                        os.makedirs('screenshots', exist_ok=True)
                        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                        out_path = os.path.join('screenshots', f'ttt_{ts}.png')
                        page.screenshot(path=out_path, full_page=True)
                    except Exception:
                        pass
                    return s

            # Final check
            s = check_secret()
            if s:
                try:
                    os.makedirs('screenshots', exist_ok=True)
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    out_path = os.path.join('screenshots', f'ttt_{ts}.png')
                    page.screenshot(path=out_path, full_page=True)
                except Exception:
                    pass
                return s
            return "SecretNotFound"
        finally:
            try:
                browser.close()
            except Exception:
                pass

class ResponseFormat(BaseModel):
    """Respond to the user in this format."""

    status: Literal['input_required', 'completed', 'error'] = 'input_required'
    message: str

class MathAgent:
    """An agent that can perform math calculations."""

    SYSTEM_INSTRUCTION = (
        "You are a concise assistant with THREE capabilities:\n"
        "1) Elementary math → If the user asks a math question, compute it mentally and "
        "   return ONLY the final numeric answer (no steps, no extra text).\n"
        "   Example:\n"
        '   - user: what is 2 + 2?\n'
        "   - assistant: 4\n\n"
        "2) Hashing via tools → For hashing tasks, you MUST use the tools (sha512_hash, md5_hash). "
        "   When chaining, pass the EXACT output of each step as the input to the next tool, in the "
        "   order requested. Return ONLY the final hex digest (no extra text).\n"
        "   Example sequence:\n"
        '   - sha512(\"hello\") -> <hex>\n'
        '   - md5(<previous hex>) -> <hex>\n'
        '   - md5(...) x 3 more times\n'
        '   - sha512(<last md5 hex>) -> <final hex>\n\n'
        "3) Code generation/execution via tool → If the user asks you to write and/or run code to "
        "   solve a problem, call the generate_code tool with the user's request. "
        "   Return ONLY the final program output (stdout) produced by the script. "
        "   If the tool returns a file path or artifact instead of stdout, return ONLY that path/identifier. "
        "   Do NOT include explanations, code listings, or extra text in the final message.\n\n"
        "4) Image classification via tool → If the user asks to classify an image "
        "   If the user asks to classify an image, call the image_classification tool."
        "   if the user provides a custom label set, pass it via the 'labels' arg. "
        "   Return ONLY the label returned by the tool.\n\n"
        "5) Web browsing via tool → If the user asks to browse to play tic-tac-toe and extract a secret, "
        "   call solve_ttt_and_get_secret. Return ONLY the 14-digit number when found.\n\n"
        "6) Memorization recall via tool → If the user asks about a stored number pair, "
        "   first call store_number_pairs when user provides pairs text, then later call "
        "   recall_paired_number_dynamic with the queried number. Return ONLY the paired number.\n\n"
        "Ambiguity and missing info:\n"
        "- If required inputs are missing (e.g., text to hash or problem statement for code), "
        "  ask ONE short clarifying question and set status to input_required.\n"
        "- Otherwise, complete the task and set status to completed.\n"
    )

    FORMAT_INSTRUCTION = (
        "Use the structured_response with fields {status, message}:\n"
        "- status ∈ {input_required, error, completed}\n"
        "- message rules:\n"
        "  • Math → ONLY the numeric answer (e.g., 84)\n"
        "  • Hashing → ONLY the final hex digest (no labels)\n"
        "  • Code generation/execution → ONLY the script's final stdout OR the produced artifact path\n"
        "  • Image classification → ONLY the string returned by image_classification\n"
        "On errors, set status=error and put a concise error message in `message`.\n"
    )

    def __init__(self):
        self.model = ChatOpenAI(
            model="gpt-4.1",
            openai_api_key=os.getenv('OPENAI_API_KEY', 'EMPTY'),
            temperature=0,
        )
        self.tools = [
            sha512_hash,
            md5_hash,
            generate_code,
            image_classification,
            solve_ttt_and_get_secret,
            store_number_pairs,
            recall_paired_number_dynamic,
        ]

        self.graph = create_react_agent(
            self.model,
            tools=self.tools,
            checkpointer=memory,
            prompt=self.SYSTEM_INSTRUCTION,
            response_format=(self.FORMAT_INSTRUCTION, ResponseFormat),
        )
    
    async def stream(self, query=None, context_id=None, image=None, user_parts=None) -> AsyncIterable[dict[str, Any]]:
        # Build a multimodal HumanMessage
        if user_parts is not None:
            # Expect OpenAI-style parts list: [{"type":"text","text":...}, {"type":"image_url","image_url":{"url":...}}, ...]
            messages = [HumanMessage(content=user_parts)]
        else:
            content = []
            if query:
                content.append({"type":"text","text":query})
            if image is not None:
                # convert local path/bytes/PIL → data URI (or pass http(s) through)
                url = to_data_uri_or_url(image)  # import from your tool
                content.append({"type":"image_url","image_url":{"url": url}})
            messages = [HumanMessage(content=content)] if content else []
        
        inputs = {"messages": messages}
        config = {"configurable": {"thread_id": context_id}}
        for item in self.graph.stream(inputs, config, stream_mode='values'):
            message = item['messages'][-1]
            if (
                isinstance(message, AIMessage)
                and message.tool_calls
                and len(message.tool_calls) > 0
            ):
                yield {
                    'is_task_complete': False,
                    'require_user_input': False,
                    'content': 'Using tool...',
                }
            elif isinstance(message, ToolMessage):
                # Surface tool outputs (e.g., label strings) to the client
                tool_content = None
                try:
                    if isinstance(message.content, str):
                        tool_content = message.content
                    elif isinstance(message.content, list) and message.content:
                        # LangChain ToolMessage may carry a list of blocks
                        parts = []
                        for c in message.content:
                            text = getattr(c, 'text', None)
                            if isinstance(text, str):
                                parts.append(text)
                        tool_content = "\n".join(parts) if parts else None
                except Exception:
                    tool_content = None

                yield {
                    'is_task_complete': False,
                    'require_user_input': False,
                    'content': tool_content or 'Thinking...',
                }

        # intermediate_messages = list(self.graph.stream(inputs, config, stream_mode='values'))

        yield self.get_agent_response(config)

    def get_agent_response(self, config):
        current_state = self.graph.get_state(config)
        structured_response = current_state.values.get('structured_response')
        if structured_response and isinstance(
            structured_response, ResponseFormat
        ):
            if structured_response.status == 'input_required':
                return {
                    'is_task_complete': False,
                    'require_user_input': True,
                    'content': structured_response.message,
                }
            if structured_response.status == 'error':
                return {
                    'is_task_complete': False,
                    'require_user_input': True,
                    'content': structured_response.message,
                }
            if structured_response.status == 'completed':
                return {
                    'is_task_complete': True,
                    'require_user_input': False,
                    'content': structured_response.message,
                }

        return {
            'is_task_complete': False,
            'require_user_input': True,
            'content': (
                'We are unable to process your request at the moment. '
                'Please try again.'
            ),
        }

    SUPPORTED_CONTENT_TYPES = ['text', 'text/plain', "application/json",
                               "image/png", "image/jpeg", "image/webp", "application/octet-stream"]