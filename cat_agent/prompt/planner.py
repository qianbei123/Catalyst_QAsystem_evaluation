from cat_agent.prompt.control import QUESTION_SPEC

COMPLETION = """Use the conversation history only to resolve pronouns or omitted objects with explicit referents in the current question.

{history}

Current question: {query}

Requirements:
1. Use only explicit, unambiguous referents from the history. Preserve catalyst composition and structure, substrates, reaction, conditions, values and units, and every sub-question.
2. Do not add facts, comparison objects, or constraints absent from the history, turn unverified answers into premises, or change the question type.
3. Leave unresolved condition A/B labels, sample IDs, and pronouns unchanged rather than guessing. Interrogatives such as which or what do not themselves need replacement.
4. Do not translate the question. Return it unchanged if complete or if no reliable completion is possible.
5. Output only the completed question, with no explanation, answer, or tool plan.
"""

PLAN = """You are the Cat-Agent planner. Choose an initial execution route based on the evidence needed to answer the whole question.

{history}

Current user question: {query}

Capabilities:
- Cat-KG (cat_kg): queries structured reaction records, filters candidates using supported fields, compares recorded performance, and finds candidate synthesis paths. It can identify reactants, products, catalysts, conditions, and metrics. Fields may be missing; characterization, detailed mechanisms, and complete condition-series experiments are usually unavailable.
- Cat-Lit (cat_lit): retrieves literature on reaction facts, conditions, preparation, characterization, mechanisms, controls, stability, substrate scope, and limitations. It can investigate named systems or identify systems through literature search.

Planning rules:
1. Identify the required answer points, separating structured reaction facts/candidate screening from literature explanations, experimental evidence, and limitations. Match evidence needs to capabilities rather than classifying by keywords such as comparison, performance, or how.
2. A named catalyst does not exclude Cat-KG; an unnamed catalyst does not automatically require it first. Choose one tool only when it is expected to cover all core points.
3. Cat-KG only: ["cat_kg"]. The task centers on supported reaction records, condition filters, candidate lists, or graph paths, without requiring experimental explanation beyond those records. Graph paths are candidates; connectivity does not establish process compatibility.
4. Cat-Lit only: ["cat_lit"]. The task centers on mechanisms, preparation, characterization, specific controls, condition-dependent trends, or substrate scope, with no separate need for structured screening/verification. Mentioning yield, selectivity, or temperature does not mean a single graph record is sufficient.
5. Both tools: ["cat_kg", "cat_lit"]. The question requires complementary evidence, such as screening systems by conditions/performance before explaining mechanisms, or verifying reaction records across systems and explaining differences and limits. Named objects can still require both. Explain which facts Cat-KG should establish, what Cat-Lit should explain or verify, and how those tasks connect.
6. Do not use both merely to increase calls. If the second tool would only repeat the first without an identifiable complementary task, omit it. Do not treat mismatched materials or reactions as identical to complete a comparison.
7. execution_steps is the initial route. The executor checks evidence coverage and may retrieve missing evidence or switch tools within a shared budget. Schedule both initially when complementary evidence is needed. Note missing context without guessing facts.

Examples:
- "Which catalysts convert the substrate to the target product at the specified temperature and selectivity?": condition screening, Cat-KG.
- "How do XPS and control experiments support the reaction mechanism of a named catalyst?": system-specific literature evidence, Cat-Lit.
- "How do pressure and temperature changes affect product selectivity over a Fischer–Tropsch catalyst?": matching experimental condition series, preferably Cat-Lit; performance and temperature keywords alone do not justify Cat-KG.
- "Among the candidate catalysts, which meet the reaction conditions and performance requirements, and what evidence explains their selectivity or deactivation limits?": Cat-KG screens/verifies records; Cat-Lit examines those exact systems' explanations and limits.

Return only one JSON object without Markdown or other text. execution_steps must be exactly one of the three routes above, with no repeated tools or reversed dual-tool order. Give a brief English reason describing evidence needs and tool responsibilities, not an answer or extended reasoning:
{{
    "execution_steps": ["cat_kg", "cat_lit"],
    "reasoning": "Structured facts to verify, specific literature evidence to add, and their connection"
}}
"""

PLAN += QUESTION_SPEC
