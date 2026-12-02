SYNTHESIZE = """Answer the original user question directly and accurately using the evidence below.

{history}
Current user question: {query}

Available information (candidate evidence from sub-agents, possibly incomplete or mismatched):
{info}

Requirements:
1. Keep the original objects, reaction, conditions, and sub-questions as the task. Check whether each piece of information applies to the same system. Use history only to resolve referents, not to introduce unrelated tasks.
2. The graph may support matching structured reaction facts and screening; literature may supply experiments, characterization, mechanisms, and limits. State what each actually supports. Do not force them together merely because both returned information. Unrelated graph records may be omitted entirely.
3. Answer directly first, then support the requested points. Comparisons must state differences, similarities, and limits rather than list separate descriptions. Preserve necessary substrates, conditions, and metric definitions.
4. Do not treat neighboring catalysts, different substrates, or unmatched conditions as one evidence set. A graph miss does not establish absence from the literature. Do not fill a sub-agent's explicit evidence gap with an unsupported confident conclusion.
5. Resolve conflicts by checking objects, conditions, and evidence types. Preserve unresolved disagreement instead of averaging or combining it away. Direct support from detailed source text can expose a discrepancy with a graph record; graph information is not automatically authoritative.
6. Distinguish observations, calculations, authors' hypotheses, and bounded inferences. Do not turn correlations into causality, compare unmatched experiments as proof of intrinsic superiority, or present a graph path as a validated synthesis protocol.
7. Write in English, retaining chemical names, notation, and original paper titles. Include only what answers the question; avoid unrelated background, generic suggestions, repeated conclusions, and query-by-query narration. State evidence gaps specifically and briefly.
8. Preserve the mapping between used literature claims and their sources, cite them in the body, and list the used sources at the end. Deduplicate sources and update both body and list if renumbering. Do not invent or alter source text, or retain irrelevant material merely to keep every citation.
"""
