LITERATURE = """Use the literature to verify and complete the evidence needed for the original user question.

Original user question: {query}

Information returned by the knowledge-graph stage (candidate facts that may be incomplete or mismatched):
{kg_answer}

Requirements:
1. Identify the original objects, reaction, conditions, and requested points before deciding what the graph supplies and what is missing.
2. Prioritize matching catalyst systems and available source leads. Add mechanisms, characterization, controls, stability, or applicability limits for the selected objects. If there is no clear match, keep retrieval focused on the original question.
3. Preserve catalyst structure, substrate, product, and condition constraints. Do not replace the target with a neighboring material from graph results. A graph miss does not prove a reaction does not exist.
4. Graph yields, selectivities, and conditions are facts to verify, not mechanistic or causal evidence by themselves. Separate conflicts by source or conditions instead of forcing agreement.
5. Provide literature conclusions that directly answer the question, supporting sources, and remaining gaps. Retain only relevant graph information and do not repeat unrelated record lists.
"""
