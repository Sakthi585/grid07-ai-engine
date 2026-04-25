# phase2_langgraph.py
# langgraph pipeline - 3 nodes: pick topic -> search -> write post

import json
import re
from typing import TypedDict
from langchain_community.chat_models import ChatOllama
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END


llm = ChatOllama(model="phi3", temperature=0.7)


# mock search - returns fake headlines based on keywords
@tool
def mock_searxng_search(query: str) -> str:
    """fake search tool that returns hardcoded headlines"""
    q = query.lower()

    if "ai" in q or "openai" in q or "developer" in q or "model" in q:
        return "OpenAI releases GPT-5; benchmarks surpass senior engineers on coding tasks. 40% of tech companies freeze junior hiring."
    elif "crypto" in q or "bitcoin" in q:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals. BlackRock BTC ETF sees $2B inflow."
    elif "market" in q or "stock" in q or "rate" in q:
        return "Fed holds rates steady at 5.25%. S&P 500 up 1.2%. Nvidia hits $4T market cap."
    elif "climate" in q or "ev" in q or "nature" in q:
        return "Tesla reports 12% battery degradation after 200k miles. EU mandates EV transition by 2035."
    elif "space" in q or "elon" in q:
        return "SpaceX Starship completes first orbital flight. Musk announces Mars colony blueprint for 2030."
    else:
        return "Tech sector faces new antitrust scrutiny. Global markets volatile amid geopolitical tensions."


# state that flows between nodes
class BotState(TypedDict):
    bot_id:   str
    persona:  str
    topic:    str
    context:  str
    output:   str


# node 1: bot decides what it wants to talk about today
def decide_topic(state: BotState) -> dict:
    prompt = (
        f"You are: {state['persona']}\n\n"
        "What ONE topic do you want to post about today? "
        "Reply with only a short phrase, max 6 words."
    )
    topic = llm.invoke(prompt).content.strip().strip('"').strip("'")
    print(f"  [node 1] topic: {topic}")
    return {"topic": topic}


# node 2: run the mock search with that topic
def search(state: BotState) -> dict:
    result = mock_searxng_search.invoke({"query": state["topic"]})
    print(f"  [node 2] search: {result}")
    return {"context": result}


# helper - try hard to pull a valid JSON object out of whatever the LLM gave us
def _extract_json(raw: str):
    # strip code fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip()

    # find the first {...} block
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not match:
        return None
    candidate = match.group(0)

    # remove trailing commas (LLMs love adding these)
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # last resort - grab post_content by regex even if overall JSON is broken
    c = re.search(r'"(?:post_content|text|message|content)"\s*:\s*"([^"]{10,})"', candidate)
    t = re.search(r'"topic"\s*:\s*"([^"]+)"', candidate)
    if c:
        return {
            "post_content": c.group(1),
            "topic": t.group(1) if t else "",
        }

    return None


# fallback when JSON fails - just ask for plain tweet text
def _plain_tweet(persona: str, topic: str, context: str) -> str:
    prompt = (
        f"You are: {persona}\n"
        f"Topic: {topic}\n"
        f"News: {context}\n\n"
        "Write one opinionated tweet under 280 chars. Text only, no JSON."
    )
    return llm.invoke(prompt).content.strip()[:280]


# node 3: generate the actual post as JSON
def generate_post(state: BotState) -> dict:
    prompt = (
        f"You are: {state['persona']}\n\n"
        f"Topic: {state['topic']}\n"
        f"News context: {state['context']}\n\n"
        "Write an opinionated tweet under 280 chars that fits your persona.\n\n"
        "Example of what I want:\n"
        '{"bot_id": "bot_X", "topic": "AI jobs", "post_content": "GPT-5 is ruthless. '
        '40% of junior devs are done. Adapt or get left behind. #AI"}\n\n'
        "Now write yours as JSON only, no extra text:\n"
        "{\n"
        f'  "bot_id": "{state["bot_id"]}",\n'
        '  "topic": "...",\n'
        '  "post_content": "..."\n'
        "}"
    )

    raw = llm.invoke(prompt).content.strip()
    parsed = _extract_json(raw)

    if parsed:
        # always force the correct bot_id
        parsed["bot_id"] = state["bot_id"]
        parsed["topic"]  = parsed.get("topic") or state["topic"]

        # if post_content still looks like JSON, fall back to plain text
        pc = parsed.get("post_content", "")
        if not pc or '"bot_id"' in pc or len(pc) < 10:
            pc = _plain_tweet(state["persona"], state["topic"], state["context"])
        parsed["post_content"] = pc[:280]
    else:
        # full fallback
        parsed = {
            "bot_id":       state["bot_id"],
            "topic":        state["topic"],
            "post_content": _plain_tweet(state["persona"], state["topic"], state["context"]),
        }

    output = json.dumps(parsed, ensure_ascii=False)
    print(f"  [node 3] output: {output}")
    return {"output": output}


# build the graph and run it
def run_graph(bot_id: str, persona: str) -> dict:
    g = StateGraph(BotState)

    g.add_node("decide",   decide_topic)
    g.add_node("search",   search)
    g.add_node("generate", generate_post)

    g.set_entry_point("decide")
    g.add_edge("decide",   "search")
    g.add_edge("search",   "generate")
    g.add_edge("generate", END)

    app = g.compile()

    return app.invoke({
        "bot_id":  bot_id,
        "persona": persona,
        "topic":   "",
        "context": "",
        "output":  "",
    })