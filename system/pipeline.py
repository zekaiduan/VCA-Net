
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import torch
from agent_parsing.common import write_json, safe_name, verify_quotes
from agent_parsing.document import load_source, source_from_parsed
from cfp_parsing.structures import constraints_from_json
from manuscript_parsing.structures import ManuscriptResult
from compliance import RuleEngine, RuleSpec, measure_document
from compliance.integrity_review import VERSION as INTEGRITY_GATE_VERSION, review_unknown
from contracts import GateResult, RuleResult
from dataset.dataset import save_encoded, collate_papers
from diagnostics import build_report
from prediction.policy import POLICY_VERSION,excluded_constraint,filter_manuscript,prediction_source,measurement_source

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()

class AssessmentPipeline:
    def __init__(self, encoder=None, client=None, llm_config=None, hard_gate_enabled=True):
        self.encoder, self._client, self.llm_config = encoder, client, llm_config
        self.hard_gate_enabled, self.owns_client = hard_gate_enabled, client is None
        self._cfp_cache = {}

    @property
    def client(self):
        if self._client is None:
            from llm.client import LLMClient
            self._client = LLMClient(self.llm_config)
        return self._client

    def close(self):
        if self.owns_client and self._client is not None:
            self._client.close()

    def prepare(self, row, out_dir, *, teacher=False, manuscript_mode="agent"):
        pass
        if row.get('input_quality_hold'):
            raise ValueError('Source input requires quality review; preserve the paper and repair it before feature preparation.')
        if manuscript_mode not in {"basic", "agent"}:
            raise ValueError("manuscript_mode must be basic or agent.")
        if manuscript_mode == "basic" and (teacher or row["split"] != "train"):
            raise ValueError("Basic preparation is training-only and cannot request semantic teachers.")
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        name = safe_name(row["paper_id"])
        previous = out_dir / f"{name}.parsing.json"
        if previous.exists():
            previous_mode = json.loads(previous.read_text(encoding="utf-8-sig")).get("manuscript_mode", "agent")
            if previous_mode != manuscript_mode:
                raise ValueError("Use separate output directories for basic and Agent caches.")
        parsed = None
        layout_parsed=None
        parse_cache_info=None
        if Path(row["manuscript_path"]).suffix.lower() == ".pdf":
            from pdf_parsing.prediction_cache import parse_prediction
            layout_parsed,parsed,parse_cache_info = parse_prediction(row["manuscript_path"], row["paper_id"],cache_dir=row.get("pdf_cache_dir"))
            source = source_from_parsed(parsed)
            layout_source=measurement_source(source_from_parsed(layout_parsed))
        else:
            source = load_source(row["manuscript_path"])
            source.document_id = row["paper_id"]
            layout_source=measurement_source(source)
            source=prediction_source(source)
        provenance = {"manuscript_sha256": file_hash(row["manuscript_path"]), "cfp_sha256": file_hash(row["cfp_path"])}
        from pdf_parsing.versioning import expected_preprocessing, require_current_provenance
        provenance["preprocessing_version"] = expected_preprocessing(row["manuscript_path"])
        provenance["prediction_policy_version"] = POLICY_VERSION
        if parse_cache_info and parse_cache_info.get('path'):
            write_json(out_dir/f"{name}.pdf_cache.json",parse_cache_info)
            provenance['parser_fingerprint']=parse_cache_info['identity']['parser_fingerprint']
        if previous.exists():
            prior=json.loads(previous.read_text(encoding="utf-8-sig"))
            require_current_provenance(prior.get("provenance",{}),row["manuscript_path"])
        if parsed is not None:
            from pdf_parsing.page_artifacts import preprocessing_summary
            write_json(out_dir/f"{name}.layout.json",preprocessing_summary(parsed.meta))
        for field in ("rule_specs", "cfp_cache", "manuscript_cache", "sanitization_audit"):
            if field == "manuscript_cache" and manuscript_mode == "basic":
                continue
            if row.get(field):
                provenance[field+"_sha256"] = file_hash(row[field])
        key = (provenance["cfp_sha256"], row["venue"], row.get("year"), row.get("cfp_cache"))
        if key not in self._cfp_cache:
            cfp = load_source(row["cfp_path"])
            if row.get("cfp_cache"):
                data = json.loads(Path(row["cfp_cache"]).read_text(encoding="utf-8-sig"))
                constraints = constraints_from_json(data["constraints"] if isinstance(data, dict) else data)
                for c in constraints:
                    verified = verify_quotes([s.to_dict() for s in c.source], cfp,
                                             allowed_ids={s.paragraph_id for s in cfp.spans}, min_words=5)
                    if not verified:
                        raise ValueError(f"Cached CFP constraint {c.constraint_id} cannot be grounded in this CFP.")
                    c.source = verified
            else:
                from cfp_parsing.agent import CFPAgent, CFPParserConfig
                agent = CFPAgent(CFPParserConfig(**asdict(self.client.config)), client=self.client)
                constraints, _ = agent.parse_document(cfp, row["venue"], row.get("year"), row.get("venue_kind", "conference"))
            if not constraints or len({c.constraint_id for c in constraints}) != len(constraints):
                raise ValueError("CFP constraints must be nonempty and have unique IDs.")
            self._cfp_cache[key] = constraints
        all_constraints = self._cfp_cache[key]
        excluded_ids={c.constraint_id for c in all_constraints if excluded_constraint(c)}
        constraints=[c for c in all_constraints if c.constraint_id not in excluded_ids]
        if not constraints:
            raise ValueError("No identity-neutral constraints remain for acceptance prediction.")
        specs = [RuleSpec(**s) for s in json.loads(Path(row["rule_specs"]).read_text(encoding="utf-8-sig"))] if row.get("rule_specs") else []
        if {s.constraint_id for s in specs}-{c.constraint_id for c in all_constraints}:
            raise ValueError("Rule adapter refers to an unknown CFP constraint.")
        specs=[s for s in specs if s.constraint_id not in excluded_ids]
        sanitization = None
        if row.get("sanitization_audit"):
            sanitization = json.loads(Path(row["sanitization_audit"]).read_text(encoding="utf-8-sig"))
            if sanitization.get("sanitized_sha256") != provenance["manuscript_sha256"]:
                raise ValueError("Sanitization audit does not match this PDF.")
        measured = measure_document(layout_source, layout_parsed, sanitization)
        provenance["integrity_gate_version"] = INTEGRITY_GATE_VERSION
        rule_gate = RuleEngine(specs).evaluate(constraints, measured)
        gate = rule_gate
        if (self.hard_gate_enabled and not gate.rejected and manuscript_mode == "agent"
                and row["split"] in {"test", "inference"}):
            gate = review_unknown(gate, source, lambda: self.client)
        gate_path = out_dir / f"{name}.gate.json"
        write_json(gate_path, {"checks": [asdict(c) for c in gate.checks], "measurements": measured, "provenance": provenance})
        result_row = dict(row, desk_rejected=gate.rejected and self.hard_gate_enabled,
                          needs_review=gate.needs_review,
                          format_detected=gate.rejected and self.hard_gate_enabled,
                          format_violation_observed=gate.rejected, hard_gate_enabled=self.hard_gate_enabled,
                          gate_path=str(gate_path), cache_path=None, provenance=provenance,
                          manuscript_mode=manuscript_mode)
        if gate.rejected and self.hard_gate_enabled:
            report = build_report(row["paper_id"], row["venue"], gate)
            write_json(out_dir / f"{name}.report.json", report)
            return result_row, None, gate
        if manuscript_mode == "basic":
            
            manuscript = ManuscriptResult(row["paper_id"], str(row["manuscript_path"]), [], {}, {},
                                          {"skipped": True, "reason": "basic training: no manuscript Agent"})
        elif row.get("manuscript_cache"):
            data = json.loads(Path(row["manuscript_cache"]).read_text(encoding="utf-8-sig"))
            require_current_provenance(data.get("provenance",{}),row["manuscript_path"])
            manuscript = ManuscriptResult.from_dict(data.get("manuscript", data))
            if manuscript.paper_id != row["paper_id"]:
                raise ValueError("Cached manuscript ID does not match the requested paper.")
            for feature in manuscript.features:
                quoted = [e.to_dict() for e in feature.evidence if e.kind == "quote"]
                if quoted and len(verify_quotes(quoted, source, allowed_ids={s.paragraph_id for s in source.spans}, min_words=1)) != len(quoted):
                    raise ValueError("Manuscript cache quote is stale or ungrounded.")
        else:
            from manuscript_parsing.agent import ManuscriptAgent, ManuscriptParserConfig
            config = ManuscriptParserConfig(**{**asdict(self.client.config),
                        "sample_workers": int(os.getenv("VCA_AGENT_SAMPLE_WORKERS", "1"))})
            manuscript = ManuscriptAgent(config, client=self.client).parse_document(source)
        before_filter=len(manuscript.features)
        manuscript=filter_manuscript(manuscript)
        write_json(out_dir/f"{name}.prediction_policy.json",{"version":POLICY_VERSION,
            "excluded_constraint_ids":sorted(excluded_ids),"blocked_feature_count":before_filter-len(manuscript.features),
            "note":"Private audit only; these fields are not acceptance predictors."})
        write_json(out_dir / f"{name}.parsing.json", {"provenance": provenance, "manuscript_mode": manuscript_mode,
                   "constraints": [c.to_dict() for c in constraints], "manuscript": manuscript.to_dict()})
        inapplicable = {r.constraint_id for r in gate.checks if r.status == "not_applicable"}
        constraints = [c for c in constraints if c.constraint_id not in inapplicable]
        if not constraints:
            raise ValueError("No applicable CFP constraints remain for neural assessment.")
        targets = {}
        if teacher and row["split"] == "train":
            from teacher import VerificationTeacher
            annotation = VerificationTeacher(self.client, sample_workers=int(os.getenv("VCA_AGENT_SAMPLE_WORKERS", "1"))).annotate(
                constraints, manuscript, split="train")
            targets = annotation["targets"]
            write_json(out_dir / f"{name}.teacher.json", annotation)
        if self.encoder is None:
            from encoders import BackboneEncoders
            self.encoder = BackboneEncoders()
        media = ([], [], [], [])
        if parsed is not None:
            from encoders.media import extract_media
            media = extract_media(row["manuscript_path"], parsed)
        images, tables, figure_locations, table_locations = media
        record = self.encoder.encode(source, manuscript, constraints, rule_gate, row["venue"],
                                     images, tables, figure_locations, table_locations, targets)
        record.metadata.update(provenance=provenance, gate=[asdict(c) for c in gate.checks],
                               hard_gate_enabled=self.hard_gate_enabled, manuscript_mode=manuscript_mode)
        record.metadata["warnings"].extend(measured["warnings"])
        cache_path = out_dir / f"{name}.pt"
        save_encoded(record, cache_path)
        result_row["cache_path"] = str(cache_path)
        return result_row, record, gate

    @torch.inference_mode()
    def assess(self, row, out_dir, model, thresholds):
        if hasattr(model,"prediction_policy_version") and model.prediction_policy_version!=POLICY_VERSION:
            raise ValueError("Legacy checkpoint prediction policy; retrain before single-paper inference.")
        result, record, gate = self.prepare(row, out_dir, teacher=False)
        if result["desk_rejected"]:
            return build_report(row["paper_id"], row["venue"], gate, thresholds=thresholds)
        device = next(model.parameters()).device
        batch = collate_papers([(record, float("nan"))], model.venues).to(device)
        model.eval()
        output = model(batch)
        return build_report(row["paper_id"], row["venue"], gate, output, batch, thresholds=thresholds,
                            hard_gate_enabled=self.hard_gate_enabled)
