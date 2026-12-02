from cat_agent.prompt.cat_kg import CAT_KG
from cat_agent.prompt.cat_lit import CAT_LIT
from cat_agent.prompt.extract import EXTRACT
from cat_agent.prompt.literature import LITERATURE
from cat_agent.prompt.naive_rag import NAIVE_RAG, NAIVE_RAG_ENGLISH_OUTPUT
from cat_agent.prompt.planner import COMPLETION, PLAN
from cat_agent.prompt.synthesize import SYNTHESIZE

__all__ = [
    "CAT_KG",
    "CAT_LIT",
    "COMPLETION",
    "EXTRACT",
    "LITERATURE",
    "NAIVE_RAG",
    "NAIVE_RAG_ENGLISH_OUTPUT",
    "PLAN",
    "SYNTHESIZE",
]
