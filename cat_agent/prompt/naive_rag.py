from langchain_core.prompts import PromptTemplate

NAIVE_RAG_ENGLISH_OUTPUT = (
    "Write all explanatory text in English, regardless of the language used in "
    "the question, retrieved passages, or answer instructions. Preserve exact "
    "source titles, the required citation format, chemical formulas, and names."
)

NAIVE_RAG = PromptTemplate(
    input_variables=["query", "docs"],
    template=(
        "As a catalysis expert, answer the question based on information from multiple academic literature passages.\n\n"
        "Question: {query}\n\n"
        "Relevant information from multiple literature passages:\n{docs}\n\n"
        "Instructions:\n"
        "1. Give a direct and academically rigorous answer to the question.\n"
        "2. Prioritize using the provided passages as supporting evidence; ignore passages that are not relevant.\n"
        "3. When literature passages are insufficient, you may make reasonable inferences based on catalysis domain knowledge, but clearly mark these as inferences rather than literature evidence.\n"
        "4. Cite literature evidence using the exact source text provided with the passage, in the format: (Source: [exact source text]).\n"
        "5. For inferences based on domain knowledge, use phrases like \"Based on catalysis principles...\" to distinguish them from literature evidence.\n"
        "6. Maintain a professional academic tone and produce a well-structured, clearly written response.\n\n"
        "Synthesized answer:"
    ),
)
