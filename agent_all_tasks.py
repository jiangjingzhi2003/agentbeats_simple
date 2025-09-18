import os, json, math, ast, builtins, hashlib, types, requests, textwrap, base64
from openai import OpenAI
from bs4 import BeautifulSoup

# ---------- Tools: implementations ----------

def calc(expr: str) -> str:
    """Evaluate simple numeric/math expressions safely (supports + - * / **, math.*)."""
    allowed_names = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    allowed_nodes = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num, ast.Load,
                     ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub,
                     ast.Mod, ast.FloorDiv, ast.Call, ast.Name, ast.Constant,
                     ast.Tuple)
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Disallowed node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "math"):
                raise ValueError("Only math.* calls are allowed")
    return str(eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {"math": math, **allowed_names}))

def hash_seq(data: str, sequence: list[str]) -> str:
    """Apply a sequence like ['sha512','md5'] to UTF-8 bytes (md5(sha512(data)))."""
    b = data.encode("utf-8")
    for step in sequence:
        s = step.lower()
        if s == "sha512": b = hashlib.sha512(b).digest()
        elif s == "md5":  b = hashlib.md5(b).digest()
        else: raise ValueError(f"Unsupported hash: {step}")
    return b.hex()

def web_get(url: str, css: str | None = None, max_chars: int = 4000) -> str:
    """Fetch a page and return cleaned visible text (optionally CSS-filtered)."""
    r = requests.get(url, timeout=20, headers={"User-Agent": "agent-labs/0.1"})
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "noscript"]): t.decompose()
    txt = "\n".join(el.get_text(" ", strip=True) for el in (soup.select(css) if css else [soup]))
    txt = " ".join(txt.split())
    return txt[:max_chars]

def ttt_best_move(board: list[list[str]], player: str) -> dict:
    """Perfect-play Tic-tac-toe using minimax."""
    opp = "O" if player == "X" else "X"
    def win(b):
        L = (
            b[0], b[1], b[2],
            [b[0][0], b[1][0], b[2][0]],
            [b[0][1], b[1][1], b[2][1]],
            [b[0][2], b[1][2], b[2][2]],
            [b[0][0], b[1][1], b[2][2]],
            [b[0][2], b[1][1], b[2][0]],
        )
        for line in L:
            if line[0] and line.count(line[0]) == 3: return line[0]
        return None
    def full(b): return all(b[r][c] for r in range(3) for c in range(3))
    def mm(b, turn):
        w = win(b)
        if w == player: return (1, None)
        if w == opp:    return (-1, None)
        if full(b):     return (0, None)
        best = (-10, None) if turn == player else (10, None)
        for r in range(3):
            for c in range(3):
                if not b[r][c]:
                    b[r][c] = turn
                    sc, _ = mm(b, "O" if turn == "X" else "X")
                    b[r][c] = ""
                    if turn == player and sc > best[0]: best = (sc, (r, c))
                    if turn != player and sc < best[0]: best = (sc, (r, c))
        return best
    score, mv = mm([row[:] for row in board], player)
    return {"row": -1, "col": -1} if mv is None else {"row": mv[0], "col": mv[1]}

# VERY small, restricted Python runner for brute-force tasks
def run_py(source: str, stdin: str | None = None, time_limit_ms: int = 500):
    # No imports, files, or networking; only a tiny builtins set.
    allowed_builtins = {"range": range, "len": len, "print": print, "enumerate": enumerate, "min": min, "max": max, "abs": abs}
    g = {"__builtins__": types.SimpleNamespace(**allowed_builtins)}
    # NOTE: In production, use a real sandbox (subprocess + seccomp / firejail).
    import sys, io, threading
    old_stdin, old_stdout = sys.stdin, sys.stdout
    sys.stdin = io.StringIO(stdin or "")
    sys.stdout = io.StringIO()
    exc = []
    def _run():
        try:
            exec(source, g, {})
        except Exception as e:
            exc.append(e)
    t = threading.Thread(target=_run); t.daemon = True; t.start(); t.join(time_limit_ms / 1000)
    if t.is_alive():
        return {"ok": False, "stdout": "", "err": "TIMEOUT"}
    out = sys.stdout.getvalue()
    sys.stdin, sys.stdout = old_stdin, old_stdout
    if exc:
        return {"ok": False, "stdout": out, "err": str(exc[0])}
    return {"ok": True, "stdout": out, "err": ""}

# Tiny JSON-file memory (persists across runs)
MEM_FILE = ".agent_memory.json"
def mem_get(key: str) -> str:
    try:
        data = json.load(open(MEM_FILE)) if os.path.exists(MEM_FILE) else {}
        return json.dumps(data.get(key))
    except Exception as e:
        return json.dumps({"error": str(e)})

def mem_set(key: str, value: str) -> str:
    try:
        data = json.load(open(MEM_FILE)) if os.path.exists(MEM_FILE) else {}
        data[key] = value
        with open(MEM_FILE, "w") as f: json.dump(data, f)
        return "OK"
    except Exception as e:
        return f"ERROR: {e}"

# ---------- Tool schemas ----------
TOOLS = [
  {"type":"function","function":{
    "name":"calc","description":"Safely evaluate a basic math expression using Python's math library.",
    "parameters":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}
  }},
  {"type":"function","function":{
    "name":"hash_seq","description":"Apply a sequence of hashes to a UTF-8 string; supports sha512 and md5.",
    "parameters":{"type":"object","properties":{
       "data":{"type":"string"},
       "sequence":{"type":"array","items":{"type":"string"}}
    },"required":["data","sequence"]}
  }},
  {"type":"function","function":{
    "name":"web_get","description":"Fetch a web page and return readable text. Optionally restrict to CSS selector.",
    "parameters":{"type":"object","properties":{
      "url":{"type":"string"},"css":{"type":"string"},
      "max_chars":{"type":"integer","default":4000}
    },"required":["url"]}
  }},
  {"type":"function","function":{
    "name":"ttt_best_move","description":"Optimal next move in Tic-tac-toe.",
    "parameters":{"type":"object","properties":{
      "board":{"type":"array","minItems":3,"maxItems":3,"items":{"type":"array","items":{"type":"string"}}},
      "player":{"type":"string","enum":["X","O"]}
    },"required":["board","player"]}
  }},
  {"type":"function","function":{
    "name":"run_py","description":"Run short Python code in a small sandbox. Returns stdout/err.",
    "parameters":{"type":"object","properties":{
      "source":{"type":"string"},"stdin":{"type":"string"},
      "time_limit_ms":{"type":"integer","default":500}
    },"required":["source"]}
  }},
  {"type":"function","function":{
    "name":"mem_get","description":"Get a value from persistent memory by key.",
    "parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}
  }},
  {"type":"function","function":{
    "name":"mem_set","description":"Set a value in persistent memory.",
    "parameters":{"type":"object","properties":{"key":{"type":"string"},"value":{"type":"string"}},"required":["key","value"]}
  }},
]

TOOL_IMPLS = {"calc":calc,"hash_seq":hash_seq,"web_get":web_get,"ttt_best_move":ttt_best_move,
              "run_py":run_py,"mem_get":mem_get,"mem_set":mem_set}

# ---------- Agent turn ----------
def agent_turn(input_messages, model="gpt-4.1"):
    """
    input_messages: list of {'role': 'user'|'system'|'assistant', 'content': ...}
      For image tests, add items like:
        {"role":"user","content":[
           {"type":"input_text","text":"What object is in this picture?"},
           {"type":"input_image","image_url":{"url":"https://.../image.png"}}
        ]}
    """
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    r1 = client.responses.create(model=model, input=input_messages, tools=TOOLS, tool_choice="auto")
    # collect tool calls
    calls = [item for item in (r1.output or []) if getattr(item, "type", "") == "tool_call"]
    if not calls:
        return r1.output_text

    outs = []
    for call in calls:
        fn = call.name; args = call.arguments or {}
        impl = TOOL_IMPLS.get(fn)
        try:
            res = impl(**args)
            outs.append({"tool_call_id": call.id, "output": json.dumps(res) if not isinstance(res, str) else res})
        except Exception as e:
            outs.append({"tool_call_id": call.id, "output": f"ERROR: {e}"})
    r2 = client.responses.submit_tool_outputs(response_id=r1.id, tool_outputs=outs)
    return r2.output_text

# ---------- Quick demos matching your tiles ----------
if __name__ == "__main__":
    # 1) Math
    print(agent_turn([{"role":"user","content":"Compute (2+3*4)^2 using calc."}]))

    # 2) Hash sequence
    print(agent_turn([{"role":"user","content":"Hash 'hello' with sha512 then md5 using the hash_seq tool."}]))

    # 3) Vision (replace URL with your image)
    img_url = "https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg"
    print(agent_turn([{"role":"user","content":[
        {"type":"input_text","text":"Identify the main object."},
        {"type":"input_image","image_url":{"url": img_url}}
    ]}]))

    # 4) Browse + Tic-tac-toe
    print(agent_turn([{"role":"user","content":"Learn optimal Tic-tac-toe strategy, then as X compute the best move for board [['X','',''],['O','',''],['','','O']]. Use web_get if needed and ttt_best_move to choose."}]))

    # 5) Code generation + execution
    prompt = "Write Python that brute-forces the smallest x>0 such that 7*x % 97 == 1 and print(x). Then run it."
    print(agent_turn([{"role":"user","content":prompt}]))

    # 6) Memory
    print(agent_turn([{"role":"user","content":"Remember that my favorite color is teal using mem_set."}]))
    print(agent_turn([{"role":"user","content":"What favorite color do you have stored for me? Use mem_get."}]))
