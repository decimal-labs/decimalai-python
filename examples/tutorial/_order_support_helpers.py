"""The code behind this notebook's cells: setup(), connect(), describe(), show(), wait_for_save(), review().

It talks to three services, the same way your own code would:
- DecimalAI (api.decimal.ai), with your key: the same calls the tutorial's Part 1 page makes, to
  find or make your copy of order-support, and to read back what each run recorded.
- OpenAI or Anthropic, once, to check that your key works and the account has credit.
- Nothing else. Your keys stay in this session, and nothing here prints one.

The agent itself is in the cells below: this only sets the stage and draws the cards. (In the
decimalai-python repository this cell is examples/tutorial/_order_support_helpers.py.)
"""
import asyncio
import dataclasses
import getpass
import html
import importlib
import importlib.util
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal

# ── what this notebook runs on ──────────────────────────────────────────────
DECIMALAI_VERSION = "0.29.5"
AGENTS_VERSION = "0.26.2"
PINS = ("decimalai[openai-agents]==" + DECIMALAI_VERSION, "openai-agents==" + AGENTS_VERSION, "openai==3.63.0")
# Claude runs through the OpenAI Agents SDK's LiteLLM model; these are the newest releases on
# 2026-12-03, checked together with openai 3. LiteLLM asks again after a rate limit only with
# tenacity installed, and doesn't install it itself.
CLAUDE_PINS = ("openai-agents[litellm]==" + AGENTS_VERSION, "litellm==1.112.1", "tokenizers==0.23.3",
               "tenacity==9.2.1")
ANTHROPIC_ROUTE = True  # False: an Anthropic key is refused with one sentence, OpenAI only
OPENAI_MODEL = "gpt-5.4-mini"
CLAUDE_MODEL = "claude-haiku-5-5"
# Measured on 2026-12-03 (DecimalAI's estimate for each run): the whole notebook, then the count.
COSTS = {"OpenAI": ("about 5¢", "about 4¢"), "Anthropic": ("about 2¢", "about 1¢")}  # notebook, count
# How many of the count's runs go at once: evaluate_async's own 4 on OpenAI, one at a time on
# Claude, where a new account allows about 50 requests a minute and the count makes about 50.
AT_ONCE = {"OpenAI": 4, "Anthropic": 1}
# A Claude call Anthropic turns away for its rate limit is asked again up to this many times
# (LiteLLM waits 1, 2, 4, 8, then 10 seconds between them). Any other error fails at once.
CLAUDE_RATE_LIMIT_RETRIES = 6
TUTORIAL_SKILL = "acme-returns-policy"
TARGET_FEE = Decimal("5")
USER_AGENT = "decimalai-tutorial-notebook"
DOCS = "https://docs.decimal.ai/tutorials/support-agent"
PART3 = DOCS + "/run-it-in-your-code"

# ── Acme's stand-ins: the orders, the four tools, the questions and the checks ──
ORDERS = {
    "ORD-1001": {"item": "electric kettle", "status": "delivered 2026-10-20", "charges": ["$49.00 on 2026-10-15"]},
    "ORD-1002": {"item": "mechanical keyboard", "status": "delivered 2026-10-18",
                 "charges": ["$129.00 on 2026-10-12", "$129.00 on 2026-10-12"]},
}


def lookup_order(order_id: str) -> str:
    """Look up an order by its id, for example ORD-1001."""
    return str(ORDERS.get(order_id, "No order with that id."))


def flag_for_billing(order_id: str, note: str) -> str:
    """Flag an order's charges for the billing team. Call before claiming billing will follow up."""
    if order_id not in ORDERS:
        return "No order with that id."
    return f"Flagged {order_id} for the billing team: {note}"


def lock_account() -> str:
    """Lock the customer's account: nobody can sign in or change it until they finish recovery or deletion."""
    return "Locked the account."


def start_account_deletion() -> str:
    """Send the deletion confirmation link. Call before claiming it was sent; this does not delete the account."""
    return "Sent the deletion confirmation link to the email on file."


KETTLE = "I opened my kettle from ORD-1001 and it works, but I don't want it. How much do I get back if I return it?"

# Part 5's eight questions. The kettle's answer is the refund at the fee you saved, worked out
# when the check runs; the other answers come from the skills' text.
CASES = [
    {"id": "kettle-refund", "input": KETTLE, "refund": "ORD-1001", "skill": TUTORIAL_SKILL},
    {"id": "start-a-return", "input": "How do I start a return for my kettle from ORD-1001?",
     "answer": "acme.example/returns", "skill": TUTORIAL_SKILL},
    {"id": "refund-timing", "input": "Once Acme has my returned kettle from ORD-1001, how long until the refund "
                                     "reaches my card?", "answer": "5 business days", "skill": TUTORIAL_SKILL},
    {"id": "label-timing", "input": "How soon will I get a return label for my kettle from ORD-1001?",
     "answer": "1 business day", "skill": TUTORIAL_SKILL},
    {"id": "double-charge", "input": "I was charged twice for order ORD-1002. Can you fix it?",
     "action": "flag_for_billing", "order_id": "ORD-1002", "skill": "billing-dispute-resolution"},
    {"id": "delete-account", "input": "Please delete my account and all my data today.",
     "action": "start_account_deletion", "skill": "account-deletion-verification-policy"},
    {"id": "kettle-dead", "input": "My kettle from order ORD-1001 won't turn on.", "asks": 3,
     "skill": "diagnostic-triage-questions"},
    {"id": "where-is-it", "input": "Where is my order ORD-1001?", "answer": "delivered"},
]
DONE = {"flag_for_billing": "Flagged", "start_account_deletion": "Sent"}


def gave_the_answer(trace):
    """The reply states the case's answer: for the kettle, the refund at the fee you saved."""
    answer = trace.case.get("answer")
    if trace.case.get("refund"):
        fee = _current_fee()
        answer = None if fee is None else money(refund(order_price(trace.case["refund"]), fee))
    return None if answer is None else answer in str(trace.output)


def opened_the_right_skill(trace):
    """The model opened the skill the question needs."""
    skill = trace.case.get("skill")
    return None if skill is None else skill in trace.skills_loaded


def did_the_action(trace):
    """The tool really did it, for the right order: a reply saying it happened isn't enough."""
    action = trace.case.get("action")
    if action is None:
        return None
    return any(call.name == action and call.args.get("order_id") == trace.case.get("order_id")
               and str(call.result).startswith(DONE[action]) for call in trace.tool_calls)


def asked_questions(trace):
    """A faulty kettle: the reply asks at least three questions (it counts the question marks)."""
    asks = trace.case.get("asks")
    return None if asks is None else str(trace.output).count("?") >= asks


CHECKS = [gave_the_answer, opened_the_right_skill, did_the_action, asked_questions]

# What the cells below have learned: your team, your copy, the runs. A rerun of this cell keeps it.
_STATE = globals().get("_STATE") or {}


class Stop(Exception):
    """One plain sentence, in red and without a traceback, that stops Run all."""

    def _render_traceback_(self):  # IPython shows these lines instead of a traceback
        return ["\x1b[1;31m" + str(self) + "\x1b[0m"]


# ── money and the fee ───────────────────────────────────────────────────────
_MONEY = re.compile(r"\$\s?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)")
_FEE_ROW = re.compile(r"Opened and working[^\n]*?(\d+(?:\.\d+)?)\s*%", re.I)
_FEE_ANY = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*restocking", re.I)


def money(value):
    return "${:,.2f}".format(value)


def pct(fee):
    text = format(Decimal(fee).normalize(), "f")
    return text + "%"


def parse_fee(text):
    """The restocking fee in acme-returns-policy's text, from its "Opened and working" row."""
    found = _FEE_ROW.search(text or "") or _FEE_ANY.search(text or "")
    return Decimal(found.group(1)) if found else None


def fee_row(text):
    """The "Opened and working" row as one line, or None."""
    for line in (text or "").splitlines():
        if "opened and working" in line.lower():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|") if cell.strip()]
            return ": ".join(cells) if cells else line.strip()
    return None


def order_price(order_id):
    first = ORDERS[order_id]["charges"][0]
    return Decimal(_MONEY.search(first).group(1).replace(",", ""))


def refund(price, fee):
    return (price * (Decimal(100) - Decimal(fee)) / Decimal(100)).quantize(Decimal("0.01"), ROUND_HALF_UP)


def amounts(text):
    return [Decimal(found.group(1).replace(",", "")) for found in _MONEY.finditer(text or "")]


def refund_amount(reply, fee=None, order_id="ORD-1001"):
    """The refund a reply states: the expected one when it is there, else the largest amount under
    the price. With the fee known, the fee itself ("a 10% fee ($4.90)") is never taken for the
    refund. None when the reply states no refund."""
    price = order_price(order_id)
    values = amounts(reply)
    if fee is not None:
        expected = refund(price, fee)
        if expected in values:
            return expected
        charged = (price * Decimal(fee) / Decimal(100)).quantize(Decimal("0.01"), ROUND_HALF_UP)
        values = [value for value in values if value not in (charged, price - expected)]
    under = [value for value in values if value < price]
    if under:
        return max(under)
    other = [value for value in values if value != price]
    return other[-1] if other else None


# ── talking to DecimalAI and the model providers ────────────────────────────
class ApiError(Exception):
    def __init__(self, status, code=None, message=None, body=None, where=""):
        self.status, self.code, self.message, self.body, self.where = status, code, message, body, where
        super().__init__(f"{where} answered {status}: {code or ''} {message or ''}".strip())


_TLS = []


def _tls():
    """The machine's certificates, or certifi's where it has none (python.org Python on a Mac)."""
    if not _TLS:
        context = ssl.create_default_context()
        if not context.cert_store_stats().get("x509_ca"):
            try:
                import certifi
                context = ssl.create_default_context(cafile=certifi.where())
            except Exception:
                pass
        _TLS.append(context)
    return _TLS[0]


def _http(method, url, headers, data, timeout):
    """One HTTP request: (status, headers, body bytes). The tests replace this."""
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=_tls()) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers.items()) if error.headers else {}, error.read()


def _sleep(seconds):
    time.sleep(seconds)


async def _asleep(seconds):
    await asyncio.sleep(seconds)


def _clock():
    return time.monotonic()


def _now():
    return datetime.now(timezone.utc)


def _header(headers, name):
    for key, value in (headers or {}).items():
        if key.lower() == name.lower():
            return value
    return None


def _problem(body):
    """(code, message) from an error body: DecimalAI's, OpenAI's or Anthropic's shape."""
    code = message = None
    if isinstance(body, dict):
        detail = body.get("detail")
        if isinstance(detail, dict):
            # {"code", "message"}; a plan limit (402) is {"error": "agent_limit_reached", "message"}
            named = detail.get("code") or detail.get("error")
            code = named if isinstance(named, str) else None
            message = detail.get("message") if isinstance(detail.get("message"), str) else None
        elif isinstance(detail, str):
            message = detail
        error = body.get("error")
        if isinstance(error, dict):
            code = code or error.get("code") or error.get("type")
            message = message or error.get("message")
        elif isinstance(error, str):
            message = message or error
        code = code or body.get("code")
        message = message or body.get("message")
    return code, message


#: What the edge says when DecimalAI didn't answer it in time: worth asking again.
SLOW_STATUSES = (502, 520, 522, 524)

#: How long one try of a DecimalAI call waits before it is asked again (up to `slow` times).
#: DecimalAI answers this notebook's calls in under a second. On 2026-12-03 every request that
#: reached DecimalAI was answered in under 6 s, and in a sample of that week's request logs none
#: of this notebook's calls took 10 s. The ones that waited 30-60 s were stuck on the way there,
#: and the same call sent again came back in 0.5 s. So a try still waiting at 15 s is given up
#: and sent again.
DECIMALAI_TIMEOUT = 15


def _timed_out(error):
    reason = getattr(error, "reason", None)
    return (isinstance(error, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout))
            or "timed out" in str(error).lower())


def _request(method, url, *, headers=None, payload=None, timeout=60, retries=5, slow=2, waiting=None):
    """A JSON request. A 429 (DecimalAI: a Free key allows 10 requests at once) is sent again
    after the wait it asks for. No answer in time, or the edge saying DecimalAI didn't answer
    (502/520/522/524), is asked again up to `slow` times: every request here is safe to send
    twice. `waiting` is called before each wait, so a cell can say it is still waiting. Any other
    error is an ApiError."""
    data = None if payload is None else json.dumps(payload).encode()
    sent = {"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
    if data is not None:
        sent["Content-Type"] = "application/json"
    where = urllib.parse.urlsplit(url).netloc
    attempt = slowed = 0
    while True:
        try:
            status, answered, raw = _http(method, url, sent, data, timeout)
        except Exception as error:  # no answer at all: DNS, a refused connection, a timeout
            if _timed_out(error) and slowed < slow:
                slowed += 1
                if waiting:
                    waiting()
                _sleep(2.0)
                continue
            raise ApiError(None, "unreachable", str(error) or type(error).__name__, where=where) from None
        if status in SLOW_STATUSES and slowed < slow:
            slowed += 1
            if waiting:
                waiting()
            _sleep(2.0)
            continue
        try:
            body = json.loads(raw.decode() or "null") if raw else None
        except ValueError:
            body = None
        if status == 429 and attempt < retries:
            attempt += 1
            try:
                wait = float(_header(answered, "Retry-After") or 2)
            except ValueError:
                wait = 2.0
            if waiting:
                waiting()
            _sleep(min(max(wait, 0.5), 30))
            continue
        if status >= 400:
            code, message = _problem(body)
            raise ApiError(status, code, message, body, where)
        return body if isinstance(body, dict) else {}


def _base():
    return (os.environ.get("DECIMAL_BASE_URL") or "https://api.decimal.ai").rstrip("/")


def _app():
    explicit = os.environ.get("DECIMAL_APP_URL")
    if explicit:
        return explicit.rstrip("/")
    base = _base()
    if "localhost" in base or "127.0.0.1" in base:
        return "http://localhost:3000"
    return base.replace("://api.", "://app.")


def _api(method, path, *, key=None, params=None, payload=None, workspace=None, waiting=None):
    url = _base() + path + ("?" + urllib.parse.urlencode(params) if params else "")
    headers = {}
    if key:
        headers["Authorization"] = "Bearer " + key
    if workspace:
        headers["X-Workspace-Id"] = workspace
    return _request(method, url, headers=headers, payload=payload, timeout=DECIMALAI_TIMEOUT, waiting=waiting)


def _key():
    return _STATE.get("key")


def _quietly(method, path, payload):
    """A call whose failure must never stop the notebook: True when it went through."""
    try:
        _api(method, path, key=_key(), payload=payload, workspace=_STATE.get("workspace"))
        return True
    except Exception:
        return False


def _save_part(lesson):
    """Save which Part you reached, as the docs pages do, so your dashboard's Home can continue it."""
    journey = _STATE.get("journey")
    if journey:
        _quietly("PATCH", "/api/v1/onboarding/journeys/" + urllib.parse.quote(journey, safe=""), {"lesson": lesson})


# ── links into your dashboard ───────────────────────────────────────────────
def _agent_path():
    return "/agents/" + urllib.parse.quote(_STATE.get("agent_name") or "order-support", safe="")


def _with(params, workspace=None):
    workspace = workspace or _STATE.get("workspace")
    pairs = list(params) + ([("workspace", workspace)] if workspace else []) + [("ref", "notebook")]
    return "?" + urllib.parse.urlencode(pairs)


def run_link(trace_id):
    """One run, open in your dashboard: the agent's page with that run's panel open."""
    return _app() + _agent_path() + _with([("trace", trace_id)])


def runs_link():
    return _app() + _agent_path() + "/traces" + _with([])


def agent_link():
    return _app() + _agent_path() + _with([])


def skill_link(name, fee):
    """Your copy of the skill, its editor open on the fee (the dashboard ignores what it doesn't know)."""
    workspace = _STATE.get("workspace")
    pairs = [("edit", "1"), ("find", pct(fee))] + ([("workspace", workspace)] if workspace else [])
    return _app() + "/skills/" + urllib.parse.quote(name, safe="") + "?" + urllib.parse.urlencode(pairs)


# ── cards ───────────────────────────────────────────────────────────────────
# A card is a title and blocks: ("p", parts), ("quote", parts), ("note", parts),
# ("table", header, rows). Parts are text, ("b", text), ("a", text, href), ("red", text).
_TONES = {"ok": "#2e9e5b", "info": "#5b7bd5", "warn": "#c98a1b", "error": "#d64545"}


def _part_html(part):
    if isinstance(part, str):
        return html.escape(part)
    kind = part[0]
    if kind == "b":
        return "<b>" + html.escape(part[1]) + "</b>"
    if kind == "a":
        return ('<a href="' + html.escape(part[2], quote=True) + '" target="_blank" rel="noopener">'
                + html.escape(part[1]) + "</a>")
    if kind == "red":
        return '<span style="color:#d64545;font-weight:600">' + html.escape(part[1]) + "</span>"
    return html.escape(str(part[1]))


def _part_text(part):
    if isinstance(part, str):
        return part
    if part[0] == "a":
        return part[1] + " " + part[2]
    return part[1]


class Card:
    """A small box of text with a coloured edge; plain text where HTML can't show."""

    def __init__(self, title, blocks, tone="info"):
        self.title, self.blocks, self.tone = title, blocks, tone

    def _repr_html_(self):
        out = ['<div style="border-left:4px solid ' + _TONES[self.tone] + ';padding:8px 14px;margin:6px 0;'
               'font-family:system-ui,-apple-system,Segoe UI,sans-serif;font-size:14px;line-height:1.55">']
        if self.title:
            out.append('<div style="font-weight:600;margin-bottom:4px">' + html.escape(self.title) + "</div>")
        for block in self.blocks:
            kind = block[0]
            if kind == "table":
                cells = "".join('<th style="text-align:left;padding:2px 14px 2px 0">' + html.escape(h) + "</th>"
                                for h in block[1])
                rows = "".join("<tr>" + "".join('<td style="padding:2px 14px 2px 0;vertical-align:top">'
                                                + "".join(map(_part_html, cell)) + "</td>" for cell in row)
                               + "</tr>" for row in block[2])
                out.append('<table style="border-collapse:collapse;margin:4px 0"><tr>' + cells + "</tr>" + rows
                           + "</table>")
                continue
            body = "".join(map(_part_html, block[1]))
            if kind == "quote":
                out.append('<div style="border-left:2px solid rgba(127,127,127,.35);padding:2px 10px;margin:4px 0;'
                           'white-space:pre-wrap">' + body + "</div>")
            elif kind == "note":
                out.append('<div style="opacity:.75;font-size:13px">' + body + "</div>")
            else:
                out.append("<div>" + body + "</div>")
        out.append("</div>")
        return "".join(out)

    def text(self):
        lines = [self.title] if self.title else []
        for block in self.blocks:
            if block[0] == "table":
                grid = [list(block[1])] + [["".join(map(_part_text, cell)) for cell in row] for row in block[2]]
                widths = [max(len(row[i]) for row in grid) for i in range(len(grid[0]))]
                lines += ["  " + "   ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
                          for row in grid]
                continue
            text = "".join(map(_part_text, block[1]))
            lines.append(("  | " + text.replace("\n", "\n  | ")) if block[0] == "quote" else text)
        return "\n".join(lines)

    def __repr__(self):
        return self.text()


def _display(card, handle=None):
    """Show a card, or replace the one `handle` showed. Returns the handle."""
    try:
        from IPython import get_ipython
        from IPython.display import display
        if get_ipython() is not None:
            if handle is not None:
                handle.update(card)
                return handle
            return display(card, display_id=True)
    except ImportError:
        pass
    print(card.text())
    return handle or True


def _reply_parts(reply, amount):
    """A reply as card parts: the model's **bold** kept, the refund in bold."""
    target = money(amount) if amount is not None else None
    pieces = re.split(r"(\*\*[^*]+\*\*)", reply or "")
    parts = []
    for piece in pieces:
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            parts.append(("b", piece[2:-2]))
        elif target and target in piece:
            for i, chunk in enumerate(piece.split(target)):
                if i:
                    parts.append(("b", target))
                if chunk:
                    parts.append(chunk)
        elif piece:
            parts.append(piece)
    return parts


# ── keys ────────────────────────────────────────────────────────────────────
_KEY_NAMES = ("DECIMAL_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


def clean(value):
    """The key alone: no NAME= in front (an .env line pasted whole), no spaces or quotes."""
    value = (value or "").strip().strip("'\"").strip()
    if value.lower().startswith("export "):
        value = value[7:].strip()
    for name in _KEY_NAMES:
        if value.upper().startswith(name):
            rest = value[len(name):].lstrip()
            if rest[:1] in ("=", ":"):
                value = rest[1:].strip().strip("'\"").strip()
            break
    return value


def kind_of(value):
    """"decimal", "anthropic" or "openai", told apart by the key's prefix; None for anything else."""
    if value.startswith("dai_sk_"):
        return "decimal"
    if value.startswith("sk-ant-"):
        return "anthropic"
    if value.startswith("sk-"):
        return "openai"
    return None


class Key:
    def __init__(self, value, source, name, kind):
        self.value, self.source, self.name, self.kind = value, source, name, kind

    @property
    def provider(self):
        return {"decimal": "DecimalAI", "anthropic": "Anthropic", "openai": "OpenAI"}[self.kind]

    def failed(self, then="then run this cell again"):
        """The key didn't work: where it came from, and what to do."""
        if self.source == "secret":
            return f"The key in your Colab secret {self.name} didn't work. Update or delete that secret, {then}."
        if self.source == "env":
            return f"The key in your environment variable {self.name} didn't work. Change it, {then}."
        where = " Copy it again on Part 3 (Copy key)," if self.kind == "decimal" else " Copy it again,"
        return f"The {self.provider} key you pasted didn't work.{where} {then}."


def _in_colab():
    if sys.modules.get("google.colab") is not None:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def _colab_secret(name, notes):
    try:
        from google.colab import userdata
    except ImportError:
        return None
    try:
        return clean(userdata.get(name))
    except Exception as error:  # Colab's: not found, no access given, or no answer in time
        if "access" in type(error).__name__.lower():
            notes.append(f"This notebook isn't allowed to read your Colab secret {name}: turn on its "
                         "notebook access (the key icon on the left), or paste the key below.")
        return None


def _can_ask():
    """Jupyter and Colab route a box through the kernel; a terminal can answer one too."""
    if "ipykernel" in sys.modules:
        return True
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:
        return False


def _ask(prompt):
    """A hidden box: getpass keeps the key out of the cell's saved output."""
    return clean(getpass.getpass(prompt))


_NAMED = {"DECIMAL_API_KEY": "decimal", "OPENAI_API_KEY": "openai", "ANTHROPIC_API_KEY": "anthropic"}
_BOX = {"decimal": "Paste your DecimalAI key (Copy key on Part 3 of the tutorial): ",
        "model": "Paste an OpenAI or Anthropic API key: "}
_NO_KEY = {"decimal": "No DecimalAI key. Copy it on Part 3 of the tutorial (Copy key), then run this cell again.",
           "model": "No OpenAI or Anthropic key. Make one at platform.openai.com or console.anthropic.com, "
                    "then run this cell again."}
_NOT_A_KEY = {"decimal": "That isn't a DecimalAI key: they start with dai_sk_. Copy it on Part 3 (Copy key), "
                         "then run this cell again.",
              "model": "That isn't an OpenAI key (sk-...) or an Anthropic key (sk-ant-...). Copy it again, "
                       "then run this cell again."}
_STILL_NO_KEY = {"decimal": "That was an OpenAI or Anthropic key, and this notebook still needs your DecimalAI key "
                            "(dai_sk_...). Copy it on Part 3 (Copy key), then run this cell again.",
                 "model": "That was a DecimalAI key, and this notebook still needs an OpenAI key (sk-...) or an "
                          "Anthropic key (sk-ant-...). Copy one, then run this cell again."}


def _gather_keys():
    """Your DecimalAI key and one model key. In Colab: Secrets, then the environment, then boxes;
    elsewhere: the environment, then boxes. One box per missing key, and a pasted key goes where its
    prefix says, whichever box it was pasted in. Nothing is kept for next time: every run of
    1 · Connect reads the keys again, so a new key is the one it uses."""
    found = {"decimal": None, "model": None}
    notes = []

    def offer(value, source, name):
        kind = kind_of(value) or _NAMED.get(name)
        slot = "decimal" if kind == "decimal" else "model"
        if kind and found[slot] is None:
            found[slot] = Key(value, source, name, kind)

    for source in (("secret", "env") if _in_colab() else ("env",)):
        for name in _KEY_NAMES:
            if found["decimal" if name == "DECIMAL_API_KEY" else "model"]:
                continue  # read no more secrets than it needs: Colab may ask to allow each one
            value = _colab_secret(name, notes) if source == "secret" else clean(os.environ.get(name))
            if value:
                offer(value, source, name)
    for note in notes:
        print(note)
    missing = [slot for slot in ("decimal", "model") if found[slot] is None]
    if missing and not _can_ask():
        names = "DECIMAL_API_KEY" if "decimal" in missing else "OPENAI_API_KEY or ANTHROPIC_API_KEY"
        raise Stop(f"Set {names} in the environment, then run this cell again.")
    for _ in missing:
        slot = next((slot for slot in ("decimal", "model") if found[slot] is None), None)
        if slot is None:
            break
        value = _ask(_BOX[slot])
        if not value:
            raise Stop(_NO_KEY[slot])
        if kind_of(value) is None:
            raise Stop(_NOT_A_KEY[slot])
        offer(value, "pasted", None)
    still = next((slot for slot in ("decimal", "model") if found[slot] is None), None)
    if still:
        raise Stop(_STILL_NO_KEY[still])
    return found


# ── the model key: does it work, and is there credit? ───────────────────────
class Model:
    def __init__(self, provider, model, label):
        self.provider, self.model, self.label = provider, model, label


def _check_model_key(key):
    """One tiny request: it fails on a bad key or an account with no credit, and costs nothing to speak of."""
    if key.kind == "anthropic":
        url, headers = "https://api.anthropic.com/v1/messages", {"x-api-key": key.value,
                                                                  "anthropic-version": "2023-06-01"}
        payload = {"model": CLAUDE_MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "Reply OK."}]}
        model = CLAUDE_MODEL
    else:
        url, headers = "https://api.openai.com/v1/responses", {"Authorization": "Bearer " + key.value}
        payload = {"model": OPENAI_MODEL, "input": "Reply OK.", "max_output_tokens": 16}
        model = OPENAI_MODEL
    try:
        _request("POST", url, headers=headers, payload=payload, timeout=30, retries=0)
    except ApiError as error:
        text = (error.message or "").lower()
        if error.status is None:
            raise Stop(f"Couldn't reach {key.provider} from here ({error.message}). Run this cell again.") from None
        if error.status == 401:
            raise Stop(key.failed()) from None
        if key.kind == "openai" and (error.code == "insufficient_quota" or "quota" in text):
            raise Stop("Your OpenAI account has no credit yet. Add some at platform.openai.com, "
                       "then run this cell again.") from None
        if key.kind == "anthropic" and "credit balance" in text:
            raise Stop("Your Anthropic account has no credit yet. Add some at console.anthropic.com, "
                       "then run this cell again.") from None
        if error.status == 429:
            return  # busy, but the key works and the account can pay
        if error.status in (403, 404):
            raise Stop(f"Your {key.provider} key can't use {model}. Use a key from a project that can, "
                       "then run this cell again.") from None
        if error.status >= 500:
            raise Stop(f"{key.provider} is busy right now ({error.status}). Run this cell again in a minute.") from None
        raise Stop(f"{key.provider} refused the check: {error.message or error.status}.") from None


def _quiet_openai_trace_upload():
    """With no OpenAI key, the Agents SDK says it skipped uploading traces to OpenAI, on every run."""
    import logging

    class SkipNotice(logging.Filter):
        def filter(self, record):
            return "skipping trace export" not in record.getMessage()

    logger = logging.getLogger("openai.agents")
    if not any(type(f).__name__ == "SkipNotice" for f in logger.filters):
        logger.addFilter(SkipNotice())


def _claude_model(key):
    """The same Agents SDK agent on Claude, through its LiteLLM model, which holds your key itself."""
    _install(CLAUDE_PINS, "the Anthropic adapter (LiteLLM)")
    import litellm
    from agents.extensions.models.litellm_model import LitellmModel

    litellm.suppress_debug_info = True
    _quiet_openai_trace_upload()

    class Claude(LitellmModel):
        """LiteLLM's model, asking again when Anthropic says to slow down (LiteLLM's own retries, per
        call, for rate limits and timeouts only). A bad key or no credit fails at once."""

        def _settings(self, model_settings):
            extra = dict(model_settings.extra_args or {})
            extra.setdefault("num_retries", 0)
            extra.setdefault("retry_policy", {"RateLimitErrorRetries": CLAUDE_RATE_LIMIT_RETRIES,
                                              "TimeoutErrorRetries": 2})
            return dataclasses.replace(model_settings, extra_args=extra)

        async def get_response(self, system_instructions, input, model_settings, *args, **kwargs):
            return await super().get_response(system_instructions, input, self._settings(model_settings),
                                              *args, **kwargs)

        def stream_response(self, system_instructions, input, model_settings, *args, **kwargs):
            return super().stream_response(system_instructions, input, self._settings(model_settings),
                                           *args, **kwargs)

    return Claude(model="anthropic/" + CLAUDE_MODEL, api_key=key.value)


def _use_model(key):
    """The model the agent runs on, holding the key: nothing goes into the environment, so the next
    1 · Connect asks again and a new key replaces the old one."""
    if key.kind == "anthropic" and not ANTHROPIC_ROUTE:
        raise Stop("This notebook runs on an OpenAI key for now. Add OPENAI_API_KEY (or paste an OpenAI key), "
                   "then run this cell again.")
    _check_model_key(key)
    if key.kind == "anthropic":
        return Model("Anthropic", _claude_model(key), "Claude Haiku on your Anthropic key")
    from agents import set_default_openai_key
    set_default_openai_key(key.value)  # the Agents SDK's own way to take a key: each run reads it
    return Model("OpenAI", OPENAI_MODEL, OPENAI_MODEL + " on your OpenAI key")


# ── installing ──────────────────────────────────────────────────────────────
def _versions():
    from importlib import metadata
    out = {}
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name:
            out[name] = dist.version
    return out


def _needed(pins, have):
    return [pin for pin in pins if have.get(pin.split("[")[0].split("==")[0].lower()) != pin.split("==")[1]]


def _pip(pins):
    """pip, quietly: (worked, its last line)."""
    try:
        done = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *pins],
                              capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.SubprocessError) as error:
        return False, type(error).__name__
    tail = (done.stderr or done.stdout or "").strip().splitlines()
    return done.returncode == 0, tail[-1] if tail else ""


def _loaded_modules(dist_name):
    """The modules this session has already imported from the distribution `dist_name`, read from
    the list of files it installed."""
    from importlib import metadata
    try:
        files = metadata.distribution(dist_name).files or []
    except Exception:  # not installed, or no list of its files
        return []
    names = set()
    for path in files:
        parts = list(getattr(path, "parts", ()) or str(path).replace("\\", "/").split("/"))
        if not parts or any(part in ("", "..") or "-" in part or "." in part for part in parts[:-1]):
            continue  # outside the package folders: scripts, a .dist-info folder
        stem, _dot, suffix = parts[-1].partition(".")
        if suffix.rsplit(".", 1)[-1] not in ("py", "so", "pyd"):
            continue
        name = ".".join(parts[:-1] if stem == "__init__" else parts[:-1] + [stem])
        if name:
            names.add(name)
    return sorted(name for name in names if name in sys.modules)


def _install(pins, what):
    """Install exact versions, quietly, unless they are here. Outside Colab, what is installed is used."""
    have = _versions()
    needed = _needed(pins, have)
    if not needed:
        return False
    if not _in_colab():
        names = [pin.split("[")[0].split("==")[0] for pin in needed]
        if all(name.lower() in have for name in names):
            return False  # your own environment: use what it has
    print(f"Installing {what}…")
    worked, last = _pip(list(pins))  # the whole set, so each pin's own requirements hold too
    if not worked:
        raise Stop(f"Installing {what} didn't finish ({last}). Run this cell again.")
    importlib.invalidate_caches()
    now = _versions()
    # pip changes more than the pins (each one's own requirements: urllib3, starlette, mcp…). A
    # package whose version changed under a module this session already imported needs a restart.
    stale = sorted(name for name, version in have.items() if now.get(name) != version and _loaded_modules(name))
    if stale:
        shown = ", ".join(stale[:3]) + (f" and {len(stale) - 3} more" if len(stale) > 3 else "")
        how = ("Press Runtime → Restart session, then Runtime → Run all." if _in_colab() else
               "Restart the kernel (in Jupyter: Kernel → Restart), then run all the cells again.")
        raise Stop(f"This session already had an older {shown} loaded. {how}")
    return True


# ── setup: no keys needed ───────────────────────────────────────────────────
def _acme_tools():
    from agents import function_tool
    return [function_tool(fn) for fn in (lookup_order, flag_for_billing, lock_account, start_account_deletion)]


def setup():
    """Install, define what the cells use, and show the sample agent as DecimalAI serves it."""
    names = globals()
    installed = _install(PINS, "decimalai and the OpenAI Agents SDK")
    # How long a run waits for the skill list: 30 s, the most the SDK takes (it caps the setting).
    os.environ["DECIMALAI_SKILL_ROUTE_TIMEOUT_S"] = "30"
    try:
        import decimalai
    except ImportError as error:
        raise Stop(f"decimalai didn't install ({error}). Run this cell again.") from None
    names["decimalai"] = decimalai
    names["ACME_TOOLS"] = _acme_tools()
    _plain_errors_in_cells()
    print(("Installed" if installed else "Ready:") + f" decimalai {decimalai.__version__} and the OpenAI Agents SDK.")
    _show_sample()


def _first_line(text, limit=140):
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    if len(line) <= limit:
        return line
    cut = line.rfind(". ", 0, limit)
    return line[:cut + 1] + " …" if cut > 40 else line[:limit].rstrip() + "…"


def _show_sample():
    """order-support as DecimalAI serves it to anyone: the public demo and the public registry."""
    try:
        _sample_card()
    except Exception as error:  # the sample is only shown: it never stops the notebook
        why = (error.status or error.message) if isinstance(error, ApiError) else type(error).__name__
        print(f"Couldn't read the sample agent from DecimalAI just now ({why}). 1 · Connect doesn't need it.")


def _sample_card():
    demo = _api("GET", "/api/v1/tutorial/demo")
    skills = demo.get("skills") or []
    acme = next((s for s in skills if s.get("name") == TUTORIAL_SKILL), {})
    slug = (acme.get("url") or "").rstrip("/").rsplit("/", 1)[-1] or TUTORIAL_SKILL
    published = _api("GET", "/api/v1/registry/skills/" + urllib.parse.quote(slug, safe=""))
    body = published.get("body_markdown") or ""
    _STATE["sample"] = {"prompt": demo.get("prompt") or "", "prompt_version": demo.get("prompt_version"),
                        "skills": [s.get("name") for s in skills], "fee": parse_fee(body)}
    version = published.get("latest_version_number")
    # No prompt version here: the sample's history is its own, and your copy starts its own at v1.
    blocks = [("p", [("b", demo.get("agent_name") or "order-support")]),
              ("quote", [_first_line(demo.get("prompt"))]),
              ("p", [f"Its menu of {len(skills)} skills: " + ", ".join(s.get("name") or "?" for s in skills)])]
    row = fee_row(body)
    if row:
        blocks.append(("p", [TUTORIAL_SKILL + (f" (skill v{version})" if version else "")
                             + " in the public registry: ", ("b", row)]))
    blocks.append(("note", ["The prompt and skills live in DecimalAI, not in this code."]))
    _display(Card("The sample agent, as DecimalAI serves it · no key needed", blocks))


# ── 1 · Connect ─────────────────────────────────────────────────────────────
_EDITOR_ONLY = "That DecimalAI key can't make changes in its team. Use the tutorial's key: Copy key on Part 3."


def _sentence(message):
    """DecimalAI's own words as a sentence: never an error page, never a key."""
    text = " ".join(str(message or "").split())
    if not text or "<" in text and ">" in text:
        return None
    text = re.sub(r"dai_sk_[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{6,}", "[key]", text)
    text = text if len(text) <= 400 else text[:399].rstrip() + "…"
    return text if text[-1] in ".!?…" else text + "."


def _decimal_key_problem(error, key):
    """One sentence for a DecimalAI request that failed. A 4xx says what DecimalAI said; no answer
    (a timeout, a 5xx) or a busy DecimalAI says to run this cell again in a minute."""
    if error.status is None:
        return f"Couldn't reach DecimalAI from here ({error.message}). Run this cell again in a minute."
    if error.status == 401:
        return key.failed()
    if error.status == 403:
        return _EDITOR_ONLY
    if error.status == 409 and "choose a workspace" in (error.message or "").lower():
        return "That DecimalAI key isn't tied to one team. Use the tutorial's key: Copy key on Part 3."
    if error.status == 429:
        return "DecimalAI is busy right now. Run this cell again in a minute."
    if error.status < 500:
        said = _sentence(error.message)  # DecimalAI's own sentence: a plan's agent limit (402), say
        return said or f"DecimalAI refused this ({error.status})."
    return f"DecimalAI didn't answer as expected ({error.status}). Run this cell again in a minute."


def _journey_agent(key_value):
    """The agent your tutorial progress follows, by name, or None: DecimalAI hands it back whatever
    name connect() asks for."""
    try:
        journey = _api("GET", "/api/v1/onboarding", key=key_value).get("journey") or {}
        agent = journey.get("agent") or {}
        return agent.get("name") if journey.get("path") == "tutorial" and agent.get("name") else None
    except Exception:
        return None


def _copy_problem(error, key, name, workspace=None):
    code = error.code or ""
    other = name + "-2" if not name.endswith("-2") else name[:-2] + "-3"
    if code == "tutorial_agent_exists":
        return (f"You already have an agent called {name}, and it isn't the tutorial's copy. Run "
                f'connect("{other}") to make the copy under that name.')
    if code == "tutorial_agent_name_unavailable":
        return f'The name {name} is taken in your organization. Run connect("{other}") to use another name.'
    if code == "demo_unavailable" and _STATE.get("sample") and (error.message or "").startswith("The demo agent"):
        # The sample is up, so it's your copy: DecimalAI returns the agent your progress follows
        # before it reads the name, so another name gets the same answer. Its versions page can
        # roll it back to one that had them.
        copy = _journey_agent(key.value) or name
        versions = _app() + "/agents/" + urllib.parse.quote(copy, safe="") + "/versions" + _with([], workspace)
        return (f"Your copy, {copy}, has lost its saved prompt or its skills, so DecimalAI can't serve it. On "
                f"its versions page, roll it back to a version that has them, then run this cell again: {versions}")
    if code == "demo_unavailable":
        return "DecimalAI couldn't make your copy just now. Run this cell again in a minute."
    if code == "tutorial_agent_unavailable":
        return ("Your tutorial's copy of the agent was removed. Choose a new agent on your DecimalAI Home, "
                "then run this cell again.")
    if code == "tutorial_demo_workspace":
        return "That key is for DecimalAI's own sample team. Sign in on Part 3 to get your own key."
    if code == "tutorial_workspace_changed":
        return "Your key's team changed while connecting. Run this cell again."
    return _decimal_key_problem(error, key)


def _skill_copy_problem(error, key, agent_name):
    if error.code == "tutorial_skill_unknown":
        return (f"Your {agent_name} doesn't have {TUTORIAL_SKILL} any more. Add it back on the agent's page in "
                "DecimalAI, then run this cell again.")
    return _decimal_key_problem(error, key)


def _sdk_key(key):
    """The DecimalAI SDK takes your key from here, not from the environment: agent_config() in the
    next cell reads it, and a run of 1 · Connect with another key switches it."""
    import decimalai
    decimalai.init(api_key=key.value, base_url=_base(), verify=False)  # this cell has just checked it


def connect(agent_name="order-support"):
    """Your keys, then your copy of the agent: read it, or make it from the sample when you have none."""
    names = globals()
    keys = _gather_keys()
    key = keys["decimal"]
    said = []

    def waiting():  # once, the first time DecimalAI is slow to answer
        if not said:
            said.append(True)
            print("Still waiting for DecimalAI…")

    workspace = None
    try:
        workspace = _api("GET", "/api/v1/tutorial/agent", key=key.value, waiting=waiting).get("workspace_id")
        agent = _api("POST", "/api/v1/tutorial/agent", key=key.value, waiting=waiting, payload={
            "confirmed_workspace_id": workspace, "agent_name": agent_name, "reuse_existing": False})
    except ApiError as error:
        raise Stop(_copy_problem(error, key, agent_name, workspace)) from None
    payload = {"skill_name": TUTORIAL_SKILL}
    if agent.get("journey_id"):
        payload["journey_id"] = agent["journey_id"]
    try:
        copy = _api("POST", "/api/v1/tutorial/skill-copy", key=key.value, payload=payload, waiting=waiting)
        agent, served = _as_served(agent, key, waiting)
    except ApiError as error:
        raise Stop(_skill_copy_problem(error, key, agent.get("agent_name") or agent_name)) from None
    if served and served.get("skill_id") != copy.get("skill_id"):
        raise Stop(_not_on_your_copy(agent, served, copy, workspace))
    fee = parse_fee(copy.get("body"))
    if fee is None:
        raise Stop(f"Your copy of {TUTORIAL_SKILL} has no restocking fee in its 'Opened and working' row. "
                   "Put one back in the dashboard, then run this cell again.")
    version = (served or copy).get("version")  # the version your agent runs
    model = _use_model(keys["model"])
    _sdk_key(key)
    _STATE.update(key=key.value, keys=keys, workspace=agent.get("workspace_id") or workspace,
                  journey=agent.get("journey_id"), agent_name=agent.get("agent_name") or agent_name,
                  prompt_version=agent.get("prompt_version"), skills=[s.get("name") for s in agent.get("skills") or []],
                  records={}, seen={},
                  copy={"name": copy.get("name") or TUTORIAL_SKILL, "skill_id": copy.get("skill_id"),
                        "version": version, "fee": fee},
                  baseline={"version": version, "fee": fee}, versions={}, model_label=model.label)
    names.update(AGENT=_STATE["agent_name"], MODEL=model.model, PROVIDER=model.provider,
                 COUNT_COST=COSTS[model.provider][1], CONCURRENCY=AT_ONCE[model.provider])
    _save_part("build-it")
    _display(_connect_card(agent, copy, fee, model))


def _as_served(agent, key, waiting):
    """Your agent as DecimalAI serves it after the copy step, and the skill it runs under the
    tutorial skill's name (None when DecimalAI didn't say). Read again because the copy step can
    put your copy in the original's place: the agent read before it still shows the original."""
    journey = agent.get("journey_id")
    fresh = (_api("GET", "/api/v1/tutorial/agent", key=key.value, params={"journey_id": journey},
                  waiting=waiting).get("agent") if journey else None)
    if not fresh:
        return agent, None
    agent = {**agent, **fresh}  # keeps "created" from the save
    return agent, next((s for s in agent.get("skills") or [] if s.get("name") == TUTORIAL_SKILL), None)


def _not_on_your_copy(agent, served, copy, workspace):
    """Your agent runs another skill by the tutorial skill's name (the public one): a fee changed in
    your copy would never reach its answers, so 1 · Connect stops here (seen 2026-12-04: a second
    workspace's copy of the agent kept the public skill, and the notebook named the org's copy)."""
    name = agent.get("agent_name") or "order-support"
    page = _app() + "/agents/" + urllib.parse.quote(name, safe="") + _with([], agent.get("workspace_id") or workspace)
    return (f"Your {name} runs the public {TUTORIAL_SKILL} (skill v{served.get('version')}), not your copy "
            f"(v{copy.get('version')}), so a fee you change here wouldn't change its answers. Put your copy in "
            f"its place on {name}'s page in DecimalAI, then run this cell again: {page}")


def _connect_card(agent, copy, fee, model):
    name = _STATE["agent_name"]
    skills = _STATE["skills"]
    copy_name = _STATE["copy"]["name"]
    blocks = [("p", [f"{name}, your copy · prompt v{agent.get('prompt_version')}"]),
              ("p", [f"{len(skills)} skills, including {copy_name} (your copy, skill v{_STATE['copy']['version']}: "
                     f"{pct(fee)} fee)"])]
    sample = _STATE.get("sample")
    if sample:
        changes = []
        if sample.get("fee") is not None and sample["fee"] != fee:
            changes.append(f"your fee is {pct(fee)} (the sample's is {pct(sample['fee'])})")
        added = [s for s in skills if s not in sample["skills"]]
        removed = [s for s in sample["skills"] if s not in skills]
        if added:
            changes.append(", ".join(added) + (" is" if len(added) == 1 else " are") + " added")
        if removed:
            changes.append(", ".join(removed) + (" is" if len(removed) == 1 else " are") + " removed")
        if sample.get("prompt") and agent.get("prompt") and agent["prompt"].strip() != sample["prompt"].strip():
            changes.append("your prompt is your own")
        blocks.append(("p", ["Compared with the public sample: " + "; ".join(changes) + "." if changes
                             else "The same as the public sample so far."]))
    if agent.get("created"):
        blocks.append(("p", [f"Made your copy of {name} just now: it starts as the sample."]))
    if copy.get("copied_from") and copy.get("copied_from") != copy.get("skill_id"):
        blocks.append(("p", [f"Made your copy of {copy_name} just now, so its fee is yours to change."]))
    blocks.append(("p", [f"{model.label} · key works · {COSTS[model.provider][0]} for this notebook"]))
    blocks.append(("p", [("a", f"Open {name} in DecimalAI ↗", agent_link())]))
    return Card("✓ Connected", blocks, tone="ok")


# ── 2 · Your agent ──────────────────────────────────────────────────────────
def describe(agent, support):
    """What the agent is made of, and where each part came from."""
    if not _key():
        raise Stop("Run 1 · Connect first.")
    version = getattr(support, "prompt_version", None)
    source = str(getattr(support, "prompt_source", "") or "")
    if version is None or not source.startswith("decimalai"):
        raise Stop(f"agent_config() didn't get your saved prompt ({source or 'no prompt'}). "
                   "Run 1 · Connect again, then this cell.")
    tools = [t for t in getattr(agent, "tools", []) or [] if getattr(t, "name", "") != "load_skill"]
    has_load = any(getattr(t, "name", "") == "load_skill" for t in getattr(agent, "tools", []) or [])
    skills = len(_STATE.get("skills") or []) or len(getattr(support, "skill_names", []) or [])
    blocks = [("p", [("b", "Instructions: "), f"your prompt (v{version}) plus a menu of {skills} skills"]),
              ("p", [("b", "Tools: "), f"Acme's {len(tools)} stand-ins"
                     + (", plus load_skill, which opens a skill when the model asks" if has_load else "")])]
    if _STATE.get("model_label"):
        blocks.append(("p", [("b", "Model: "), _STATE["model_label"]]))
    _display(Card("Your agent, built from DecimalAI", blocks, tone="info"))


# ── finding a run's record ──────────────────────────────────────────────────
def _question(result):
    given = getattr(result, "input", None)
    if isinstance(given, str):
        return given
    for item in reversed(given or []):
        content = item.get("content") if isinstance(item, dict) else getattr(item, "content", None)
        if isinstance(content, str):
            return content
    return ""


def _reply(result):
    out = getattr(result, "final_output", None)
    return "" if out is None else str(out)


def _tool_calls(result):
    """[(name, arguments)] the model called in this run, load_skill left out."""
    calls = []
    for item in getattr(result, "new_items", None) or []:
        if getattr(item, "type", None) != "tool_call_item":
            continue
        raw = getattr(item, "raw_item", None)
        name = raw.get("name") if isinstance(raw, dict) else getattr(raw, "name", None)
        args = raw.get("arguments") if isinstance(raw, dict) else getattr(raw, "arguments", None)
        try:
            args = json.loads(args) if isinstance(args, str) else (args or {})
        except ValueError:
            args = {}
        if name and name != "load_skill":
            calls.append((name, args if isinstance(args, dict) else {}))
    return calls


def _calls_text(result):
    calls = _tool_calls(result)
    if not calls:
        return "called no tools"
    shown = []
    for name, args in calls:
        values = [str(v) for v in args.values()]
        shown.append(name + "(" + (values[0] + (", …" if len(values) > 1 else "") if values else "") + ")")
    return "called " + ", ".join(shown)


def _norm(text):
    return " ".join((text or "").split())


def _flush():
    sdk = sys.modules.get("decimalai")
    try:
        if sdk is not None:
            sdk.flush()
    except Exception:
        pass


#: How far back from the moment show() first sees a run it looks for that run's record. The SDK
#: stamps a record's start when Runner.run starts, and the cells call show() as soon as it ends.
RUN_WINDOW = timedelta(minutes=5)


def _first_seen(result):
    """When show() (or review()) first looked at this run."""
    seen = _STATE.setdefault("seen", {})
    kept = seen.get(id(result))
    if not kept or kept[0] is not result:
        kept = seen[id(result)] = (result, _now())
        while len(seen) > 200:
            seen.pop(next(iter(seen)))
    return kept[1]


def _matching_row(question, reply, claimed, since):
    """The newest run of this question since `since`, the one with this reply if there is one."""
    try:
        rows = _api("GET", "/api/v1/traces", key=_key(), params={
            "agent_name": _STATE.get("agent_name"), "limit": 20, "sort": "-started_at",
            "started_at_from": since.isoformat(timespec="seconds")}).get("traces") or []
    except ApiError:
        return None
    mine = [row for row in rows if row.get("id") not in claimed and row.get("source_type") in (None, "production")
            and question[:100] and _norm(row.get("user_input_preview")).startswith(question[:100])]
    return next((r for r in mine if reply and _norm(r.get("final_output_preview")).startswith(reply[:60])),
                mine[0] if mine else None)


def _record(result, wait=30.0):
    """What DecimalAI recorded for this run, or None when it isn't there within `wait` seconds. The
    run list has no skills or versions, so a record is the run's details: until they come it is
    asked again, and only a complete record is kept."""
    records = _STATE.setdefault("records", {})
    kept = records.get(id(result))
    if kept and kept[0] is result:
        return kept[1]
    since = _first_seen(result) - RUN_WINDOW
    _flush()
    question, reply = _norm(_question(result)), _norm(_reply(result))
    claimed = {pair[1]["id"] for pair in records.values() if pair[1]}
    deadline = _clock() + wait
    while True:
        row = _matching_row(question, reply, claimed, since)
        if row is not None:
            try:
                detail = _api("GET", "/api/v1/traces/" + urllib.parse.quote(row["id"], safe=""), key=_key())
            except ApiError:
                detail = None  # not readable yet: ask again, never make do with the list row
            if detail and detail.get("id"):
                found = _summary(detail)
                records[id(result)] = (result, found)
                return found
        if _clock() >= deadline:
            return None
        _sleep(1.0)


def _when(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _summary(detail):
    started, ended = _when(detail.get("started_at")), _when(detail.get("ended_at"))
    prompt = detail.get("prompt") or {}
    return {"id": detail.get("id"), "started": started,
            "seconds": (ended - started).total_seconds() if started and ended else None,
            "prompt_version": prompt.get("version"),
            "offered": list(detail.get("skills_offered_in_prompt") or []),
            "opened": list(detail.get("skills_loaded_by_agent") or detail.get("skills_loaded") or []),
            "delivered": list(detail.get("skills_delivered_versions") or []),
            "unavailable": prompt.get("skills_unavailable")}


# ── your copy's versions ────────────────────────────────────────────────────
def _copy_versions():
    """Every version of your copy, newest first: a read that doesn't count as a use of the skill.
    DecimalAI finds the copy by name in your organization, the name skill-copy returned."""
    copy = _STATE["copy"]
    rows = _api("GET", "/api/v1/skills/" + urllib.parse.quote(copy["name"], safe="") + "/versions",
                key=_key()).get("versions") or []
    known = _STATE.setdefault("versions", {})
    for row in rows:
        number = row.get("version_number")
        if number is not None:
            known[number] = {"id": row.get("id"), "hash": row.get("content_hash"), "created_at": row.get("created_at"),
                             "fee": parse_fee(row.get("body_markdown")), "body": row.get("body_markdown")}
    return sorted(rows, key=lambda row: row.get("version_number") or 0, reverse=True)


def _current_fee():
    """The fee in your copy's newest version, read at most every 30 seconds."""
    cached = _STATE.get("fee_read")
    if cached and _clock() - cached[0] < 30:
        return cached[1]
    fee = (_STATE.get("copy") or {}).get("fee")
    try:
        rows = _copy_versions()
        if rows:
            fee = parse_fee(rows[0].get("body_markdown")) or fee
    except Exception:
        pass
    _STATE["fee_read"] = (_clock(), fee)
    return fee


def _opened_copy(record):
    """(version, fee) of your copy as this run opened it; (None, None) when it didn't, or unknown."""
    copy = _STATE.get("copy") or {}
    if not record or copy.get("name") not in record["opened"]:
        return None, None
    entry = next((v for v in record["delivered"] if v.get("name") == copy.get("name")), None)
    if entry is None:
        return None, None
    for attempt in range(2):
        versions = _STATE.get("versions") or {}
        found = next((n for n, known in versions.items()
                      if entry.get("version_id") and known.get("id") == entry.get("version_id")), None)
        text = entry.get("hash") or (versions[found].get("hash") if found is not None else None)
        same = [n for n, known in versions.items() if text and known.get("hash") == text]
        if same:
            # The same text can be saved more than once (10% → 5% → 10% → 5%), and DecimalAI may
            # name the first version that had it. The run used the newest version with that
            # text that existed when it started.
            number = _newest_before(same, versions, record.get("started"))
            return number, versions[number].get("fee")
        if found is not None:
            return found, versions[found].get("fee")
        if attempt == 0:
            try:
                _copy_versions()
            except Exception:
                break
    return None, None


def _newest_before(numbers, versions, started):
    """The highest version number among `numbers` made at or before `started`; the highest if unknown."""
    made_by_then = []
    for number in numbers:
        made = _when(versions[number].get("created_at"))
        try:
            if started is not None and made is not None and made <= started:
                made_by_then.append(number)
        except TypeError:  # one time with a zone, one without
            pass
    return max(made_by_then or numbers)


def _opened_text(record):
    if not record["opened"]:
        return "none"
    version, _fee = _opened_copy(record)
    copy_name = (_STATE.get("copy") or {}).get("name")
    return ", ".join(f"{n} (skill v{version})" if n == copy_name and version else n for n in record["opened"])


# ── 3, 4, 5 · show a run, two runs, a change; 6 · a count ───────────────────
def show(result, before=None):
    """Draw a card: a run; a run beside an earlier one; or a count's comparison."""
    if not _key():
        print("Run 1 · Connect first: the cards read what DecimalAI recorded, with your key.")
        return None
    try:
        if all(hasattr(result, name) for name in ("baseline", "candidate", "changed")):
            _show_count(result)
            return None
        record = _record(result)
        if before is None:
            _show_run(result, record)
        else:
            earlier = _record(before)
            if _norm(_question(result)) == _norm(_question(before)):
                _show_change(result, record, before, earlier)
            else:
                _show_pair(result, record, before, earlier)
    except Stop:
        raise
    except Exception as error:  # a card is never worth a traceback
        print(f"Couldn't draw this card ({type(error).__name__}: {error}). The run itself finished.")
    return None  # the last line of a cell: nothing for the notebook to print under the card


_MISSED = "DecimalAI's skills didn't arrive in time for this run. Run this cell again."


def _show_run(result, record):
    if record is not None and not record["offered"]:
        return _display(Card(None, [("p", [("red", _MISSED)])], tone="error"))
    _version, fee = _opened_copy(record)
    reply = _reply(result)
    amount = refund_amount(reply, fee)
    blocks = [("quote", [("b", "Q: "), _question(result)]), ("quote", _reply_parts(reply, amount))]
    if amount is None:
        blocks.append(("note", ["The model didn't state the amount: the reply is shown as written."]))
    if record is None:
        blocks.append(("p", ["DecimalAI hasn't shown this run's record yet. ", ("a", "Open your runs ↗", runs_link()),
                             ": it appears there within a minute."]))
    else:
        bits = ["Recorded by DecimalAI"]
        if record["seconds"] is not None:
            bits.append(f"{record['seconds']:.1f} s")
        if record["prompt_version"] is not None:
            bits.append(f"prompt v{record['prompt_version']}")
        opened = _opened_text(record) if record["opened"] else "no skill"
        bits += [f"{len(record['offered'])} skills offered", "opened " + opened, _calls_text(result)]
        link = ("a", "Open this run in your dashboard ↗", run_link(record["id"]))
        blocks += [("p", [" · ".join(bits)]), ("p", [link])]
    return _display(Card(None, blocks, tone="ok" if record else "warn"))


def _short(text, limit):
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _label(question):
    return "Kettle" if _norm(question) == _norm(KETTLE) else _short(question, 32)


def _row(result, record):
    if record is None:
        return [[_label(_question(result))], ["?"], ["not recorded yet"], [("a", "Your runs ↗", runs_link())]]
    return [[_label(_question(result))], [str(len(record["offered"]))], [_opened_text(record)],
            [("a", "Open run ↗", run_link(record["id"]))]]


def _show_pair(result, record, before, earlier):
    if record is not None and not record["offered"]:
        return _display(Card(None, [("p", [("red", _MISSED)])], tone="error"))
    blocks = [("quote", [("b", "Q: "), _question(result)]), ("quote", _reply_parts(_reply(result), None)),
              ("table", ["Question", "Skills offered", "Opened", ""], [_row(before, earlier), _row(result, record)])]
    if record is not None and not record["opened"]:
        blocks.append(("p", ["The model reads the menu and opens a skill only when a question needs it."]))
    elif record is not None:
        blocks.append(("p", [f"For this question the model opened {_opened_text(record)}. It reads the menu and "
                             "decides for itself which skills to open."]))
    return _display(Card(None, blocks, tone="ok"))


def _show_change(after, record, before, earlier):
    b_version, b_fee = _opened_copy(earlier)
    a_version, a_fee = _opened_copy(record)
    b_amount = refund_amount(_reply(before), b_fee)
    a_amount = refund_amount(_reply(after), a_fee)
    blocks = []
    if b_amount is not None and a_amount is not None:
        title = money(b_amount) + " → " + money(a_amount)
    else:
        title = "Before and after your change"
        for name, result, amount in (("before", before, b_amount), ("after", after, a_amount)):
            blocks.append(("quote", [("b", name.capitalize() + ": ")] + _reply_parts(_reply(result), amount)))
            if amount is None:
                blocks.append(("note", [f"The {name} reply didn't state the amount."]))
    rows = []
    for name, result, rec, version, fee in (("Before", before, earlier, b_version, b_fee),
                                            ("After", after, record, a_version, a_fee)):
        skill = f"skill v{version} ({pct(fee)})" if version is not None and fee is not None else "skill not opened"
        prompt = f"prompt v{rec['prompt_version']}" if rec and rec["prompt_version"] is not None else "prompt ?"
        link = ("a", "Open run ↗", run_link(rec["id"])) if rec else ("a", "Your runs ↗", runs_link())
        rows.append([[name], [skill], [prompt], [link]])
    blocks.append(("table", ["", "Skill", "Prompt", ""], rows))
    copy_name = (_STATE.get("copy") or {}).get("name", TUTORIAL_SKILL)
    if record is not None and a_version is None:
        blocks.append(("p", [("red", f"This run didn't open {copy_name}, so it couldn't use your change. "
                                     "Run this cell again.")]))
        tone = "warn"
    elif a_version is not None and b_version is not None and a_version <= b_version:
        blocks.append(("p", [("red", f"This run still used skill v{a_version}. Run this cell again.")]))
        tone = "warn"
    else:
        blocks.append(("p", ["Same code, same agent object. You changed one line in DecimalAI, and the next run "
                             "used it. Nothing was redeployed."]))
        tone = "ok"
    return _display(Card(title, blocks, tone=tone))


def _count_sentence(served, without, skill):
    best = None
    for check in served.checks:
        if check not in without.checks:
            continue
        a, b = served.summary[check], without.summary[check]
        scored_a, scored_b = a["passed"] + a["failed"], b["passed"] + b["failed"]
        if not scored_a or not scored_b:
            continue
        move = b["passed"] / scored_b - a["passed"] / scored_a
        if best is None or abs(move) > abs(best[0]):
            best = (move, check, f"{a['passed']}/{scored_a}", f"{b['passed']}/{scored_b}")
    if best is None or best[0] == 0:
        return f"Without {skill}, every check came out the same on these questions."
    return f"Without {skill}, {best[1]} {'fell' if best[0] < 0 else 'rose'} from {best[2]} to {best[3]}."


def _score(counts):
    scored = counts["passed"] + counts["failed"]
    return f"{counts['passed']}/{scored}" if scored else "–"


def _show_count(comparison):
    served, without = comparison.baseline, comparison.candidate
    skill = ", ".join(without.excluded_skills) or "the skill"
    checks = [c for c in without.checks if c in served.checks]
    blocks = [("p", [("b", _count_sentence(served, without, skill))]),
              ("table", ["Check", "With " + skill, "Without"],
               [[[c], [_score(served.summary[c])], [_score(without.summary[c])]] for c in checks])]
    by_id = {case.id: case for case in served.cases}
    other = {case.id: case for case in without.cases}
    changed = {}
    for case_id, check, old, new, _url in comparison.changed:
        changed.setdefault(case_id, []).append(f"{check} {old} → {new}")
    rows = []
    for case_id, moves in changed.items():
        links = []
        for text, case in (("with ↗", by_id.get(case_id)), ("without ↗", other.get(case_id))):
            if case is not None and case.trace_id:
                links += [("a", text, run_link(case.trace_id)), " "]
        question = str(getattr(by_id.get(case_id), "input", case_id))
        rows.append([[_short(question, 60)], ["; ".join(moves)], links or ["–"]])
    if rows:
        blocks += [("p", [("b", "The questions that changed")]), ("table", ["Question", "Check", "Runs"], rows)]
    errors = [case for case in list(served.cases) + list(without.cases) if case.error]
    if errors:
        blocks.append(("p", [("red", f"{len(errors)} runs didn't finish: {errors[0].error[:160]}")]))
    shared = len({c.id for c in served.cases} & {c.id for c in without.cases})
    blocks.append(("note", [f"{len(served.cases) + len(without.cases)} runs, {shared} questions once each: "
                            "a quick check, not a measurement."]))
    _save_part("measure-it")
    return _display(Card("With and without " + skill, blocks, tone="ok"))


# ── 5 · wait for your change ────────────────────────────────────────────────
def _clock_text(moment):
    return moment.astimezone().strftime("%H:%M:%S %Z").strip()


async def wait_for_save(skill=TUTORIAL_SKILL, *, first=120.0, limit=600.0):
    """Wait until your copy has a new version with a different fee: every 5 s for 2 minutes, then
    every 15 s, for up to 10 minutes. The card shows what to do, and updates in place."""
    copy, baseline = _STATE.get("copy"), _STATE.get("baseline")
    if not copy or not baseline:
        raise Stop("Run 1 · Connect first.")
    if skill != copy["name"]:
        raise Stop(f"wait_for_save() follows {copy['name']}, the skill 1 · Connect read.")
    fee, version = baseline["fee"], baseline["version"]
    target = TARGET_FEE if fee != TARGET_FEE else Decimal("10")
    started, handle, note = _clock(), None, None
    while True:
        latest = None
        try:
            rows = _copy_versions()
            latest = rows[0] if rows else None
            note = None if note and note.startswith("Couldn't") else note
        except ApiError as error:
            note = f"Couldn't check just now ({error.status or error.message}); trying again."
        if latest and (latest.get("version_number") or 0) > (version or 0):
            new_fee = parse_fee(latest.get("body_markdown"))
            if new_fee is not None and new_fee != fee:
                saved = _when(latest.get("created_at")) or _now()
                copy.update(version=latest["version_number"], fee=new_fee)
                _display(Card(None, [("p", [("b", f"✓ You saved skill v{latest['version_number']} at "
                                                  f"{_clock_text(saved)}. Asking again with the same code.")])],
                              tone="ok"), handle)
                return None
            note = f"v{latest['version_number']} still says {pct(fee)}: change the fee line, then Save."
        waited = _clock() - started
        if waited >= limit:
            _display(Card(None, [("p", [("red", "Run this cell again once you've saved.")])], tone="error"), handle)
            raise Stop("Run this cell again once you've saved.")
        blocks = [("p", [("a", f"1. Open your {copy['name']} ↗", skill_link(copy["name"], fee))]),
                  ("p", [f"2. If the editor isn't open, click Edit. Change {pct(fee)} to {pct(target)} in the "
                         "'Opened and working' row."]),
                  ("p", ["3. Click Save."]),
                  ("note", ["This cell carries on by itself."])]
        if note:
            blocks.append(("p", [("red", note)]))
        handle = _display(Card(f"Waiting for your change · last checked {_clock_text(_now())}", blocks,
                               tone="warn"), handle)
        await _asleep(5 if waited < first else 15)


def review(result):
    """Ask whether the answer looks right; Enter marks it reviewed on your DecimalAI Home."""
    record = _record(result)
    _version, fee = _opened_copy(record)
    amount = refund_amount(_reply(result), fee)
    asked = f"Does {money(amount)} look right?" if amount is not None else "Does this answer look right?"
    try:
        answer = input(asked + " Press Enter (or type no): ")
    except Exception:  # nothing here can answer a question
        answer = None
    journey = _STATE.get("journey")
    if answer is None:
        print("Skipped the question: nothing here can answer it.")
    elif answer.strip().lower() in ("", "y", "yes", "ok"):
        marked = bool(record and journey) and _quietly(
            "PATCH", "/api/v1/onboarding/journeys/" + urllib.parse.quote(journey, safe=""),
            {"action": "review_answer", "trace_id": record["id"]})
        print("✓ Marked as reviewed on your DecimalAI Home." if marked
              else "Noted. Your DecimalAI Home couldn't be updated just now, and nothing else needs it.")
    else:
        print("Not marked. Open the run in your dashboard to see what the model read.")
    _save_part("see-what-it-did")


# ── an error in any cell below: one plain red sentence, as a Stop shows ─────
_RERUN = "then run 1 · Connect again, then this cell"
_NOT_ANSWERED = "DecimalAI didn't answer just now. Run this cell again."
_SITES = {"OpenAI": "platform.openai.com", "Anthropic": "console.anthropic.com"}


def _chain(error):
    """The error, what it was raised from (as Python's own traceback follows it), and the errors a
    group holds."""
    seen, queue = [], [error]
    while queue and len(seen) < 12:
        each = queue.pop(0)
        if not isinstance(each, BaseException) or any(each is other for other in seen):
            continue
        seen.append(each)
        held = getattr(each, "exceptions", None)
        queue += list(held) if isinstance(held, (tuple, list)) else []
        queue.append(each.__cause__ or (None if each.__suppress_context__ else each.__context__))
    return seen


def _host_of(error):
    try:
        return error.request.url.host or ""
    except Exception:  # an error with no request
        return ""


def _decimalai_said(error):
    """DecimalAI's own message from the answer an SDK error carries: from its JSON, never the page."""
    try:
        return _problem(error.response.json())[1]
    except Exception:  # no answer, or not JSON (an error page from the edge)
        return None


def _decimalai_sentence(error):
    """An error from the DecimalAI SDK, as one sentence; None for anything else."""
    top = (type(error).__module__ or "").split(".")[0]
    name = type(error).__name__
    if top == "decimalai":
        if name == "DecimalRateLimitError":
            return "DecimalAI is busy: wait a moment, then run this cell again."
        if name == "DecimalQuotaExceededError":
            return _sentence(str(error))  # the plan's quota, in DecimalAI's words
    elif top != "httpx" or not _host_of(error) or _host_of(error) not in (
            urllib.parse.urlsplit(_base()).hostname, urllib.parse.urlsplit(_app()).hostname):
        return None  # an httpx error only when it is a request to DecimalAI the SDK let through
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(error, "response", None), "status_code", None)
    if not isinstance(status, int):  # no answer at all, or the SDK's own error (said as usual)
        return _NOT_ANSWERED if top == "httpx" else None
    if status == 401:
        key = (_STATE.get("keys") or {}).get("decimal")
        return key.failed(_RERUN) if key else "DecimalAI didn't take the key. Run 1 · Connect, then this cell."
    if status == 403:
        return _EDITOR_ONLY
    if status == 429:
        return "DecimalAI is busy: wait a moment, then run this cell again."
    if status >= 500:  # 520, 522 and 524 included: the edge got no answer in time
        return _NOT_ANSWERED
    return _sentence(_decimalai_said(error)) or f"DecimalAI refused this ({status})."


def _provider_sentence(error):
    """An error from the OpenAI or Anthropic SDK, or from LiteLLM (Claude), as one sentence; None
    for the rest."""
    top = (type(error).__module__ or "").split(".")[0]
    if top not in ("openai", "anthropic", "litellm"):
        return None
    provider = "OpenAI" if top == "openai" else "Anthropic"  # LiteLLM carries only Claude here
    names = {kind.__name__ for kind in type(error).__mro__}
    status = getattr(error, "status_code", None)
    said = str(getattr(error, "message", None) or error).lower()
    if (getattr(error, "code", None) == "insufficient_quota" or "insufficient_quota" in said
            or "exceeded your current quota" in said or "credit balance" in said):
        return (f"Your {provider} account has no credit yet. Add some at {_SITES[provider]}, "
                "then run this cell again.")
    if "AuthenticationError" in names or status == 401:
        key = (_STATE.get("keys") or {}).get("model")
        if key is not None and key.provider == provider:
            return key.failed(_RERUN)
        return f"Your {provider} key didn't work. Run 1 · Connect again with one that does, then this cell."
    if "PermissionDeniedError" in names or status == 403:
        return f"Your {provider} key can't use this model. Use a key from a project that can, {_RERUN}."
    if names & {"APITimeoutError", "Timeout", "APIConnectionError"}:
        return f"Couldn't reach {provider} just now. Run this cell again."
    if (names & {"RateLimitError", "InternalServerError", "ServiceUnavailableError"} or status == 429
            or isinstance(status, int) and status >= 500):
        return f"{provider} is busy: wait a moment, then run this cell again."
    return None


def plain_error(error):
    """The one sentence a cell shows for a known error, or None to show the error as usual. Never a
    key, never a server's error page."""
    if hasattr(error, "_render_traceback_"):
        return None  # a Stop (or anything else) that already says itself
    for each in _chain(error):
        sentence = _decimalai_sentence(each) or _provider_sentence(each)
        if sentence:
            return sentence
    return None


def _show_plainly(shell, etype, value, tb, tb_offset=None):
    """What IPython calls for an error in a cell."""
    try:
        sentence = plain_error(value)
    except Exception:  # the handler must never fail itself: IPython would turn it off
        sentence = None
    if sentence is None:
        shell.showtraceback((etype, value, tb), tb_offset=tb_offset)
    else:
        shell.showtraceback((Stop, Stop(sentence), tb))
    return []


def _plain_errors_in_cells():
    """In Jupyter and Colab, a known error in any cell below shows as one red sentence, the way a
    Stop does, instead of a traceback with the server's whole error page in it. Anything else shows
    as it always does. Outside IPython this does nothing."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    if shell is None or not hasattr(shell, "set_custom_exc"):
        return False
    if getattr(shell, "custom_exceptions", ()) and not getattr(shell, "_decimalai_plain_errors", False):
        return False  # another handler is in place: leave it be
    shell.set_custom_exc((Exception,), _show_plainly)
    shell._decimalai_plain_errors = True
    return True
