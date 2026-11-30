
from dataclasses import dataclass
import math
import operator
from contracts import RuleResult, GateResult

@dataclass
class RuleSpec:
    constraint_id: str
    metric: str
    operator: str
    expected: object
    applicability: str = "applicable"  
    tolerance: float = 0.0

    def __post_init__(self):
        if self.operator not in {"<=", "<", ">=", ">", "==", "contains_all", "all==", "all>=", "all_in"}:
            raise ValueError("Unsupported rule operator.")
        if self.applicability not in {"applicable", "unknown", "not_applicable"}:
            raise ValueError("Invalid applicability.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Rule tolerance must be finite and nonnegative.")

def auto_spec(c):
    pass




    value = c.expected_value
    if not isinstance(value, dict):
        return None
    applicability = "unknown" if c.conditions != "N/A" or c.exceptions != "N/A" else "applicable"
    
    metric, op, expected = value.get("metric"), value.get("operator"), value.get("value")
    if metric == "sections":
        return None
    if metric in {"paper_sizes", "page_orientations"}:
        if op == "all_in" and isinstance(expected, list) and expected and all(isinstance(x, str) for x in expected):
            return RuleSpec(c.constraint_id, metric, op, expected, applicability)
        return None
    unit = str(value.get("unit", "")).lower()
    if metric in {"dominant_font_size_pt", "observed_body_font_sizes_pt"} and unit in {"pt", "points", "point"}:
        if metric == "observed_body_font_sizes_pt":
            op = {"==": "all==", ">=": "all>="}.get(op, op)
        if op in {"==", ">=", "all==", "all>="} and type(expected) in (int, float):
            return RuleSpec(c.constraint_id, metric, op, expected, applicability)
    if unit not in {"page", "pages"}:
        return None
    scope = str(value.get("scope", "")).lower()
    if scope in {"body", "main text", "main_text", "main paper", "main_body", "main body"}:
        metric = "body_pages"
    elif scope in {"all", "total", "entire manuscript", "entire paper"}:
        metric = "total_pages"
    else:
        return None  
    if value.get("operator") not in {"<=", "<", ">=", ">", "=="} or not isinstance(value.get("value"), (int, float)):
        return None
    return RuleSpec(c.constraint_id, metric, value["operator"], value["value"], applicability)

class RuleEngine:
    def __init__(self, specs=(), check_integrity=True):
        self.specs = {s.constraint_id: s for s in specs}
        if len(self.specs) != len(specs):
            raise ValueError("Duplicate RuleSpec constraint IDs.")
        self.check_integrity = check_integrity

    def evaluate(self, constraints, measurements):
        known_ids = {c.constraint_id for c in constraints}
        if set(self.specs) - known_ids:
            raise ValueError("A rule adapter refers to a constraint not present in this CFP.")
        results = []
        for c in constraints:
            if c.checkability != "machine-checkable":
                continue
            spec = self.specs.get(c.constraint_id) or auto_spec(c)
            expected_metric = c.expected_value.get("metric") if isinstance(c.expected_value, dict) else None
            if (spec is not None and spec.metric == "sections") or (spec is None and expected_metric == "sections"):
                continue
            blocking = c.requirement_level == "mandatory" and c.type in {"Format", "Structure"}
            def result(status, reason, observed=None, evidence=None):
                return RuleResult(c.constraint_id, status, reason, observed, c.expected_value,
                                  evidence or [], blocking)
            if not c.source or not all(s.verified for s in c.source):
                results.append(result("unknown", "CFP source has not been verified.")); continue
            if spec is None or spec.applicability == "unknown":
                results.append(result("unknown", "No unambiguous executable rule/applicability.")); continue
            if spec.applicability == "not_applicable":
                results.append(result("not_applicable", "Explicitly inapplicable submission condition.")); continue
            observed = measurements["values"].get(spec.metric)
            evidence = measurements["evidence"].get(spec.metric, [])
            body_font_rule = spec.metric == "observed_body_font_sizes_pt" and spec.operator in {"all==", "all>="}
            def font_violates(item):
                size = item.get("size_pt")
                if not isinstance(size, (int, float)) or not isinstance(spec.expected, (int, float)):
                    return False
                if spec.operator == "all==":
                    return abs(size - spec.expected) > spec.tolerance
                return size < spec.expected - spec.tolerance
            uncertain_fonts = [item for item in measurements["evidence"].get("uncertain_body_font_sizes_pt", [])
                               if font_violates(item)] if body_font_rule else []
            quality = measurements.get("quality",{}).get(spec.metric,{})
            if quality.get("status") == "unknown":
                results.append(result("unknown", "Measurement is uncertain: "+"; ".join(quality.get("reasons",[])),
                                      observed,evidence)); continue
            if observed is None or observed == "N/A":
                reason = ("Potential font violation has uncertain body-text membership." if uncertain_fonts
                          else "Required document measurement is unavailable.")
                results.append(result("unknown", reason, evidence=evidence + uncertain_fonts)); continue
            try:
                if spec.operator in {"all==", "all>="}:
                    if not isinstance(observed, list) or not observed or type(spec.expected) not in (int, float):
                        raise TypeError("all comparison needs numeric observations")
                    if not all(type(x) in (int, float) and math.isfinite(x) for x in observed):
                        raise ValueError("Invalid observation")
                    passed = all(abs(x-spec.expected) <= spec.tolerance if spec.operator == "all==" else x >= spec.expected-spec.tolerance for x in observed)
                elif spec.operator == "all_in":
                    if not isinstance(observed, list) or not observed or not isinstance(spec.expected, list):
                        raise TypeError("all_in needs nonempty lists")
                    passed = set(observed).issubset(spec.expected)
                elif spec.operator == "contains_all":
                    if not isinstance(observed, list) or not isinstance(spec.expected, list):
                        raise TypeError("contains_all needs lists")
                    passed = set(spec.expected).issubset(observed)
                elif spec.operator == "==":
                    passed = (abs(observed-spec.expected) <= spec.tolerance if
                              type(observed) in (int, float) and type(spec.expected) in (int, float) else observed == spec.expected)
                else:
                    if type(observed) not in (int, float) or type(spec.expected) not in (int, float):
                        raise TypeError("Numeric comparison needs numbers")
                    if not math.isfinite(observed) or not math.isfinite(spec.expected):
                        raise ValueError("Non-finite measurement")
                    op = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt}[spec.operator]
                    adjusted = spec.expected + (spec.tolerance if spec.operator in {"<", "<="} else -spec.tolerance)
                    passed = op(observed, adjusted)
                sufficient = bool(evidence)
                if passed and uncertain_fonts:
                    results.append(result("unknown", "Potential font violation has uncertain body-text membership.",
                                          observed, uncertain_fonts))
                    continue
                if not passed and body_font_rule:
                    evidence = [item for item in evidence if item.get("kind") == "pdf_body_font_span"
                                and font_violates(item)]
                    sufficient = any(e.get("page") and e.get("bbox") and e.get("quote") for e in evidence)
                if not passed and spec.metric in {"paper_sizes", "page_orientations"} and spec.operator == "all_in":
                    key = "paper_size" if spec.metric == "paper_sizes" else "orientation"
                    evidence = [e for e in evidence if e.get(key) in observed and e[key] not in spec.expected]
                    sufficient = any(e.get("page") and e.get("kind") == "pdf_page_geometry" for e in evidence)
                if spec.metric in {"body_pages","main_text_pages"}:
                    import re
                    sufficient = any(e.get("page")==observed and e.get("kind") not in {"section_boundary","excluded_end_statement"}
                        and (e.get("kind") in {"figure","table","vector_figure"} and e.get("bbox")
                             or e.get("quote") and not re.fullmatch(r"[\d\s.,()\[\]]+",e["quote"].strip())) for e in evidence)
                if not passed and blocking and not sufficient:
                    results.append(result("unknown", "A blocking violation requires document evidence.",observed,evidence))
                else:
                    results.append(result("pass" if passed else "fail", f"{spec.metric} {spec.operator} {spec.expected}", observed, evidence))
            except (TypeError, ValueError):
                results.append(result("unknown", "Measurement and rule values are incompatible.", observed, evidence))
        if self.check_integrity:
            unfinished = measurements["values"].get("unfinished_content")
            evidence = measurements["evidence"].get("unfinished_content", [])
            if unfinished is True and not evidence:
                unfinished = None
            results.append(RuleResult("integrity:unfinished_content", "unknown" if unfinished is None else "fail" if unfinished else "pass",
                "Manuscript completeness check (system policy, not an invented CFP constraint).", unfinished, False,
                evidence, True))
        return GateResult(results)
