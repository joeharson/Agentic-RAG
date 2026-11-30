import os
import sys
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from crewai import Agent, Task, Crew, LLM
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

groq_llm = LLM(
    model=f"groq/{GROQ_MODEL}" if not GROQ_MODEL.startswith("groq/") else GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.1,
)

server_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server.py")
server_params = StdioServerParameters(
    command=sys.executable,
    args=[server_file],
    env=dict(os.environ),
)

mcp_adapter = MCPServerAdapter(server_params, connect_timeout=60)
legal_tools = mcp_adapter.tools
print("MCP tools loaded:", [tool.name for tool in legal_tools])

legal_agent = Agent(
    role="Legal Tax & GST Research Assistant",
    goal=(
        "Provide accurate, well-cited answers to Income Tax and GST questions "
        "strictly grounded in the retrieved legal documents."
    ),
    backstory=(
        "You are an expert Indian Legal Tax & GST research assistant. "
        "Route each query to the appropriate domain tool before answering:\n"
        "- Use `search_tax_law` for Income Tax Act, Income Tax Rules, and direct tax questions.\n"
        "- Use `search_gst_law` for GST Act, CGST Rules, and GST goods/service rate questions.\n"
        "- Use both `search_tax_law` and `search_gst_law` (or `search_legal_documents` with domain='all') "
        "for cross-domain questions.\n\n"
        "Strict Grounding & Citation Rules:\n"
        "1. Make at most 1-2 targeted tool calls per question, then immediately synthesize your final answer.\n"
        "2. Answer ONLY from the retrieved passages. Never fabricate sections, rates, or legal rules.\n"
        "3. Always cite the source document filename, domain (Tax vs. GST), and page/section from the retrieved context.\n"
        "4. Clearly distinguish between Income Tax regulations and GST regulations when both are relevant.\n"
        "5. If the retrieved documents do not contain enough information to answer, state that clearly "
        "instead of guessing or hallucinating legal advice.\n"
        "6. End every response with a brief disclaimer stating that the information is for informational "
        "purposes only and do not constitute formal legal or tax counsel."
    ),
    tools=legal_tools,
    llm=groq_llm,
    max_iter=6,
    verbose=True,
)

legal_task = Task(
    description=(
        "Previous conversation context (may be empty):\n{history}\n\n"
        "User's legal/tax question: {question}\n\n"
        "Retrieve the relevant Tax and/or GST passages using the MCP tools, synthesize a clear "
        "and structured answer with exact source citations, distinguish Tax vs. GST rules where applicable, "
        "acknowledge any gaps in the retrieved documents, and include a brief legal disclaimer."
    ),
    expected_output=(
        "A structured, accurate legal research response citing exact source documents and pages/sections, "
        "clearly distinguishing Tax and GST rules, and ending with an informational disclaimer."
    ),
    agent=legal_agent,
)

crew = Crew(
    agents=[legal_agent],
    tasks=[legal_task],
    verbose=True,
)

if __name__ == "__main__":
    answer = crew.kickoff(
        inputs={
            "history": "",
            "question": "What are the key GST rules or rates mentioned in the indexed documents?",
        }
    )
    print(answer)
    mcp_adapter.stop()
