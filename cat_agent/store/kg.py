from __future__ import annotations

from typing import Any
import unicodedata

from langchain_core.tools import StructuredTool
from neo4j import GraphDatabase, Query

from config import load_neo4j_config
from cat_agent.pipeline.retrieval_controller import current_controller

SKIPPED_REACTANTS = (
    "Hydrogen",
    "Carbon Dioxide",
    "Water",
    "Carbon Monoxide",
    "Oxygen",
    "Nitrogen",
)

# Formula case matters: CO is carbon monoxide, while Co is cobalt.
COMPOUND_ALIASES = {
    "H2": "Hydrogen", "CO2": "Carbon Dioxide", "CO": "Carbon Monoxide",
    "H2O": "Water", "O2": "Oxygen", "N2": "Nitrogen", "CH4": "Methane",
    "CH3OH": "Methanol", "C2H5OH": "Ethanol", "H2O2": "Hydrogen Peroxide",
}
NAME_REPLACEMENTS = tuple(zip("₀₁₂₃₄₅₆₇₈₉‐‑‒–—−", "0123456789------"))


def normalized_name(name: str) -> str:
    # Retain brackets, stereochemical prefixes, supports, and loading values.
    return name.translate(str.maketrans(dict(NAME_REPLACEMENTS))).strip().lower()


def name_expr(field: str) -> str:
    for old, new in NAME_REPLACEMENTS:
        field = f"replace({field}, '{old}', '{new}')"
    return f"toLower(trim({field}))"


def number_expr(field: str) -> str:
    return f"toFloat(replace({field}, '%', ''))"


def temperature_expr(field: str) -> str:
    return f"toFloat(replace({field}, ' K', ''))"


def potential_expr(field: str) -> str:
    return f"toFloat(replace({field}, ' V', ''))"


class ReactionSearch:
    def __init__(
        self,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ):
        if uri is None or username is None or password is None:
            cfg = load_neo4j_config()
            uri = uri or cfg["uri"]
            username = username or cfg["username"]
            password = password or cfg["password"]
            database = database if database is not None else cfg.get("database")
        self.database = database
        self.driver = GraphDatabase.driver(uri, auth=(username, password))

    def run(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        controller = current_controller.get()
        if controller:
            # A cancelled multi-step search must not keep issuing new database queries.
            query = Query(query, timeout=controller.transport("neo4j_kg", 120))
        with self.driver.session(database=self.database) as session:
            return [record.data() for record in session.run(query, params or {})]

    def compound_names(self, name: str) -> list[str]:
        lookup = COMPOUND_ALIASES.get(unicodedata.normalize("NFKC", name).strip(), name)
        candidates = [normalized_name(lookup)]
        # An unspecified glucose query may match either enantiomer. Never erase
        # D/L qualifiers from a specified input or silently choose one isomer.
        if candidates == ["glucose"]:
            candidates.extend(["d-glucose", "l-glucose"])
        rows = self.run(
            f"MATCH (c:Compound) WHERE {name_expr('c.name')} IN $names "
            "RETURN DISTINCT c.name AS name ORDER BY name",
            {"names": candidates},
        )
        exact = [row["name"] for row in rows if normalized_name(row["name"]) == candidates[0]]
        return exact or [row["name"] for row in rows] or [lookup]

    def compound_name(self, name: str) -> str:
        names = self.compound_names(name)
        # Tools with a scalar target must not silently resolve ambiguous names.
        return names[0] if len(names) == 1 else name

    def find_reactions(
        self,
        product_names: list[str] | None = None,
        reactant_names: list[str] | None = None,
        catalyst_names: list[str] | None = None,
        reaction_type: str | None = None,
        min_temperature: float | None = None,
        max_temperature: float | None = None,
        min_yield: float | None = None,
        min_selectivity: float | None = None,
        min_faradaic_efficiency: float | None = None,
        solvent_names: list[str] | None = None,
        is_heterogeneous: bool | None = None,
        publication_year_start: int | None = None,
        publication_year_end: int | None = None,
        min_citations: int | None = None,
        applied_potential_min: float | None = None,
        applied_potential_max: float | None = None,
        light_source: str | None = None,
        support_material: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        product_groups = [self.compound_names(name) for name in product_names or []]
        reactant_groups = [self.compound_names(name) for name in reactant_names or []]
        products = list(dict.fromkeys(name for group in product_groups for name in group))
        match = ["MATCH (reaction:Reaction)"]
        where = []
        params: dict[str, Any] = {"limit": limit}
        if products:
            match.append("MATCH (reaction)-[rp:has_product]->(product:Compound)")
            where.append("product.name IN $products")
            params["products"] = products
        if reactant_groups:
            where.append("ALL(names IN $reactant_groups WHERE ANY(name IN names WHERE name IN reaction.reactantList))")
            params["reactant_groups"] = reactant_groups
        if catalyst_names:
            match.append("MATCH (catalyst:Catalyst)-[:is_catalyst_of]->(reaction)")
            where.append(f"ANY(name IN $catalysts WHERE {name_expr('catalyst.name')} CONTAINS name)")
            params["catalysts"] = [normalized_name(name) for name in catalyst_names]
        if solvent_names:
            where.append("ALL(name IN $solvents WHERE name IN reaction.solventList)")
            params["solvents"] = solvent_names
        if reaction_type:
            where.append("reaction.reactionType = $reaction_type")
            params["reaction_type"] = reaction_type
        if min_temperature is not None:
            where.append(f"reaction.temperature IS NOT NULL AND {temperature_expr('reaction.temperature')} >= $min_temperature")
            params["min_temperature"] = min_temperature
        if max_temperature is not None:
            where.append(f"reaction.temperature IS NOT NULL AND {temperature_expr('reaction.temperature')} <= $max_temperature")
            params["max_temperature"] = max_temperature
        if min_yield is not None and products:
            where.append(f"rp.yield IS NOT NULL AND {number_expr('rp.yield')} >= $min_yield")
            params["min_yield"] = min_yield
        if min_selectivity is not None and products:
            where.append(f"rp.selectivity IS NOT NULL AND {number_expr('rp.selectivity')} >= $min_selectivity")
            params["min_selectivity"] = min_selectivity
        if min_faradaic_efficiency is not None and products:
            where.append(
                f"rp.faradaicEfficiency IS NOT NULL AND {number_expr('rp.faradaicEfficiency')} >= $min_faradaic_efficiency"
            )
            params["min_faradaic_efficiency"] = min_faradaic_efficiency
        if is_heterogeneous is not None:
            where.append("reaction.isHeterogeneous = $is_heterogeneous")
            params["is_heterogeneous"] = "true" if is_heterogeneous else "false"
        if publication_year_start is not None or publication_year_end is not None or min_citations is not None:
            match.append("MATCH (article:Article)-[:is_article_of]->(reaction)")
        if publication_year_start is not None:
            where.append("toInteger(substring(article.pubDate, 0, 4)) >= $year_start")
            params["year_start"] = publication_year_start
        if publication_year_end is not None:
            where.append("toInteger(substring(article.pubDate, 0, 4)) <= $year_end")
            params["year_end"] = publication_year_end
        if min_citations is not None:
            where.append("article.citations IS NOT NULL AND toInteger(article.citations) >= $min_citations")
            params["min_citations"] = min_citations
        if applied_potential_min is not None:
            where.append(f"reaction.appliedPotential IS NOT NULL AND {potential_expr('reaction.appliedPotential')} >= $potential_min")
            params["potential_min"] = applied_potential_min
        if applied_potential_max is not None:
            where.append(f"reaction.appliedPotential IS NOT NULL AND {potential_expr('reaction.appliedPotential')} <= $potential_max")
            params["potential_max"] = applied_potential_max
        if light_source:
            where.append("reaction.lightSource CONTAINS $light_source")
            params["light_source"] = light_source
        if support_material:
            where.append("reaction.support CONTAINS $support")
            params["support"] = support_material
        returns = [
            "reaction.ID AS id",
            "reaction.catalyst_name AS catalyst",
            "reaction.reactantList AS reactants",
            "reaction.productList AS products",
            "reaction.temperature AS temperature",
            "reaction.reactionType AS reaction_type",
            "reaction.doi AS doi",
            "reaction.reactionTime AS reaction_time",
            "reaction.solventList AS solvents",
            "[(reaction)-[metric:has_product]->(reported:Compound) | "
            "{product: reported.name, product_yield: metric.yield, selectivity: metric.selectivity, "
            "faradaic_efficiency: metric.faradaicEfficiency}] AS product_metrics",
        ]
        if products:
            returns.extend(["product.name AS product", "rp.yield AS product_yield", "rp.selectivity AS selectivity",
                            "rp.faradaicEfficiency AS faradaic_efficiency"])
        query = "\n".join(match)
        if where:
            query += "\nWHERE " + " AND ".join(where)
        query += "\nRETURN DISTINCT " + ", ".join(returns) + "\nLIMIT $limit"
        rows = self.run(query, params)
        for row in rows:
            ambiguous = []
            for field, inputs, groups in (("reactants", reactant_names or [], reactant_groups),
                                          ("products", product_names or [], product_groups)):
                for original, names in zip(inputs, groups):
                    if len(names) > 1:
                        ambiguous.append({"input": original, "candidates": names,
                                          "matched": [name for name in names if name in (row.get(field) or [])]})
            if ambiguous:
                row["name_resolution"] = ambiguous
        return rows

    def find_catalysts(
        self,
        product_names: list[str] | None = None,
        reactant_names: list[str] | None = None,
        min_yield: float | None = None,
        reaction_type: str | None = None,
        min_temperature: float | None = None,
        max_temperature: float | None = None,
        is_heterogeneous: bool | None = None,
        support_material: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        products = [self.compound_name(name) for name in product_names or []]
        reactants = [self.compound_name(name) for name in reactant_names or []]
        match = ["MATCH (catalyst:Catalyst)-[:is_catalyst_of]->(reaction:Reaction)"]
        where = []
        params: dict[str, Any] = {"limit": limit}
        if products:
            match.append("MATCH (reaction)-[rp:has_product]->(product:Compound)")
            where.append("product.name IN $products")
            params["products"] = products
        if reactants:
            where.append("ALL(name IN $reactants WHERE name IN reaction.reactantList)")
            params["reactants"] = reactants
        if min_yield is not None and products:
            where.append(f"rp.yield IS NOT NULL AND {number_expr('rp.yield')} >= $min_yield")
            params["min_yield"] = min_yield
        if reaction_type:
            where.append("reaction.reactionType = $reaction_type")
            params["reaction_type"] = reaction_type
        if min_temperature is not None:
            where.append(f"{temperature_expr('reaction.temperature')} >= $min_temperature")
            params["min_temperature"] = min_temperature
        if max_temperature is not None:
            where.append(f"{temperature_expr('reaction.temperature')} <= $max_temperature")
            params["max_temperature"] = max_temperature
        if is_heterogeneous is not None:
            where.append("reaction.isHeterogeneous = $is_heterogeneous")
            params["is_heterogeneous"] = "true" if is_heterogeneous else "false"
        if support_material:
            where.append("reaction.support CONTAINS $support")
            params["support"] = support_material
        query = "\n".join(match)
        if where:
            query += "\nWHERE " + " AND ".join(where)
        yields = f"avg({number_expr('rp.yield')})" if products else "null"
        query += f"""
        RETURN catalyst.name AS catalyst,
               count(DISTINCT reaction) AS reaction_count,
               {yields} AS avg_yield
        ORDER BY reaction_count DESC
        LIMIT $limit
        """
        return self.run(query, params)

    def analyze_reaction_trends(
        self,
        product_name: str,
        reactant_names: list[str] | None = None,
        reaction_type: str | None = None,
        year_range: int = 10,
    ) -> list[dict[str, Any]]:
        product = self.compound_name(product_name)
        reactants = [self.compound_name(name) for name in reactant_names or []]
        where = ["toInteger(substring(reaction.pubDate, 0, 4)) >= $start_year"]
        params: dict[str, Any] = {"product": product, "start_year": 2026 - year_range}
        if reactants:
            where.append("ALL(name IN $reactants WHERE name IN reaction.reactantList)")
            params["reactants"] = reactants
        if reaction_type:
            where.append("reaction.reactionType = $reaction_type")
            params["reaction_type"] = reaction_type
        query = f"""
        MATCH (product:Compound {{name: $product}})<-[rp:has_product]-(reaction:Reaction)
        WHERE {' AND '.join(where)}
        RETURN toInteger(substring(reaction.pubDate, 0, 4)) AS year,
               reaction.reactionType AS reaction_type,
               count(DISTINCT reaction) AS publication_count,
               avg({number_expr('rp.yield')}) AS avg_yield
        ORDER BY year
        """
        return self.run(query, params)

    def compare_catalyst_performance(
        self,
        product_name: str,
        reactant_names: list[str],
        catalyst_names: list[str],
        reaction_type: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "product": self.compound_name(product_name),
            "reactants": [self.compound_name(name) for name in reactant_names],
            "catalysts": [normalized_name(name) for name in catalyst_names],
        }
        where = [
            "ALL(name IN $reactants WHERE name IN reaction.reactantList)",
            f"ANY(name IN $catalysts WHERE {name_expr('catalyst.name')} CONTAINS name)",
        ]
        if reaction_type:
            where.append("reaction.reactionType = $reaction_type")
            params["reaction_type"] = reaction_type
        query = f"""
        MATCH (catalyst:Catalyst)-[:is_catalyst_of]->(reaction:Reaction)-[rp:has_product]->(product:Compound {{name: $product}})
        WHERE {' AND '.join(where)}
        RETURN catalyst.name AS catalyst,
               avg({number_expr('rp.yield')}) AS avg_yield,
               max({number_expr('rp.yield')}) AS max_yield,
               avg({number_expr('rp.selectivity')}) AS avg_selectivity,
               count(DISTINCT reaction) AS reaction_count
        ORDER BY avg_yield DESC
        """
        return self.run(query, params)

    def find_optimal_reaction_conditions(
        self,
        product_name: str,
        reactant_names: list[str],
        reaction_type: str | None = None,
        min_yield: float | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "product": self.compound_name(product_name),
            "reactants": [self.compound_name(name) for name in reactant_names],
            "limit": limit,
        }
        where = ["ALL(name IN $reactants WHERE name IN reaction.reactantList)"]
        if reaction_type:
            where.append("reaction.reactionType = $reaction_type")
            params["reaction_type"] = reaction_type
        if min_yield is not None:
            where.append(f"rp.yield IS NOT NULL AND {number_expr('rp.yield')} >= $min_yield")
            params["min_yield"] = min_yield
        query = f"""
        MATCH (catalyst:Catalyst)-[:is_catalyst_of]->(reaction:Reaction)-[rp:has_product]->(product:Compound {{name: $product}})
        WHERE {' AND '.join(where)}
        RETURN catalyst.name AS catalyst, reaction.temperature AS temperature,
               reaction.reactionTime AS reaction_time, reaction.solventList AS solvents,
               reaction.reactionType AS reaction_type, rp.yield AS product_yield,
               rp.selectivity AS selectivity
        ORDER BY rp.yield IS NULL, {number_expr('rp.yield')} DESC
        LIMIT $limit
        """
        return self.run(query, params)

    def reactions_producing(self, product: str, condition: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        where = [
            "m.temperature IS NOT NULL",
            "NOT $product IN m.reactantList",
        ]
        params: dict[str, Any] = {"product": product, "limit": limit}
        if condition.get("yield_limitation", 0):
            where.append(f"r.yield IS NOT NULL AND {number_expr('r.yield')} > $min_yield")
            params["min_yield"] = condition["yield_limitation"]
        if condition.get("selectivity_limitation", 0):
            where.append(f"r.selectivity IS NOT NULL AND {number_expr('r.selectivity')} > $min_selectivity")
            params["min_selectivity"] = condition["selectivity_limitation"]
        if condition.get("temperature"):
            where.append(f"{temperature_expr('m.temperature')} >= $temp_min AND {temperature_expr('m.temperature')} <= $temp_max")
            params["temp_min"], params["temp_max"] = condition["temperature"]
        if condition.get("reactionType"):
            where.append("m.reactionType = $reaction_type")
            params["reaction_type"] = condition["reactionType"]
        if condition.get("must_contain"):
            where.append("ALL(name IN $must_contain WHERE name IN m.reactantList)")
            params["must_contain"] = [self.compound_name(name) for name in condition["must_contain"]]
        if condition.get("must_not_contain"):
            where.append("NONE(name IN $must_not_contain WHERE name IN m.reactantList)")
            params["must_not_contain"] = [self.compound_name(name) for name in condition["must_not_contain"]]
        if condition.get("citations", 0):
            where.append("toInteger(m.citations) >= $citations")
            params["citations"] = condition["citations"]
        if condition.get("impactEffect", 0):
            where.append("toFloat(m.impactEffect) >= $impact")
            params["impact"] = condition["impactEffect"]
        if condition.get("pubDate", 0):
            where.append("toInteger(substring(m.pubDate, 0, 4)) >= $pub_date")
            params["pub_date"] = condition["pubDate"]
        query = f"""
        MATCH (s:Compound {{name: $product}})<-[r:has_product]-(m:Reaction)
        WHERE {' AND '.join(where)}
        RETURN m.ID AS id, m.catalyst_name AS catalyst, m.temperature AS temperature,
               m.reactantList AS reactants, m.productList AS products,
               m.reactionType AS reaction_type, m.isHeterogeneous AS is_heterogeneous,
               m.support AS support, r.yield AS product_yield, r.selectivity AS selectivity
        LIMIT $limit
        """
        return self.run(query, params)

    def search_synthesis_path(
        self,
        target_compound: str,
        step_conditions: list[dict[str, Any]] | None = None,
        all_conditions: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        target = self.compound_name(target_compound)
        steps = [dict(item) for item in (step_conditions or [{}])]
        shared = all_conditions or {}
        for step in steps:
            for key in ("citations", "impactEffect", "pubDate"):
                if key not in step and shared.get(key):
                    step[key] = shared[key]
        # The query walks backward from product to reactants, so conditions are in reverse synthesis order.
        backward = list(reversed(steps))
        frontier: list[tuple[list[dict[str, Any]], str]] = [([], target)]
        for condition in backward:
            expanded: list[tuple[list[dict[str, Any]], str]] = []
            for path, compound in frontier:
                for reaction in self.reactions_producing(compound, condition, limit):
                    reactants = [
                        name
                        for name in reaction["reactants"]
                        if name not in SKIPPED_REACTANTS and name != target
                    ]
                    expanded.append((path + [reaction], reactants[0] if reactants else compound))
                    if len(expanded) >= limit:
                        break
                if len(expanded) >= limit:
                    break
            if not expanded:
                break
            frontier = expanded
        paths = []
        for reactions, feedstock in frontier:
            ordered = list(reversed(reactions))
            paths.append(
                {
                    "feedstock": feedstock,
                    "target": target,
                    "score": path_score(ordered),
                    "steps": ordered,
                }
            )
        paths.sort(key=lambda item: item["score"], reverse=True)
        return paths[:limit]

    def as_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(self.find_reactions),
            StructuredTool.from_function(self.find_catalysts),
            StructuredTool.from_function(self.analyze_reaction_trends),
            StructuredTool.from_function(self.compare_catalyst_performance),
            StructuredTool.from_function(self.find_optimal_reaction_conditions),
            StructuredTool.from_function(self.search_synthesis_path),
        ]


def path_score(steps: list[dict[str, Any]]) -> float:
    score = 0.0
    for left, right in zip(steps, steps[1:]):
        if left.get("is_heterogeneous") and left.get("is_heterogeneous") == right.get("is_heterogeneous"):
            score += 50
        if left.get("catalyst") and left.get("catalyst") == right.get("catalyst"):
            score += 200
        if left.get("support") and left.get("support") == right.get("support"):
            score += 100
        try:
            temp_left = float(str(left.get("temperature", "")).replace(" K", ""))
            temp_right = float(str(right.get("temperature", "")).replace(" K", ""))
        except ValueError:
            continue
        score += 30000 / (abs(temp_left - temp_right) + 30)
    return score
