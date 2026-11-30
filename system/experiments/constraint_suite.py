





from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .constraint_suite_data import GROUP_COUNTS, read_json, write_json, sha256, validate_annotations


def preflight(root):
    root = Path(root).resolve()
    protocol = read_json(root / "protocol.json")
    metadata = read_json(root / "model/metadata.json")
    annotations = read_json(root / "annotations.json")
    inputs = read_json(root / "inputs.json")
    validate_annotations(annotations, metadata)
    if protocol["expected_groups"] != GROUP_COUNTS:
        raise ValueError("Protocol group counts differ from this study.")
    for name, expected in protocol["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or not p.is_file() or sha256(p) != expected:
            raise ValueError("Missing/changed frozen artifact: " + name)
    code_root=Path(__file__).resolve().parents[1]
    for name,expected_hash in protocol.get('code_files',{}).items():
        path=(code_root/name).resolve()
        if not path.is_relative_to(code_root) or not path.is_file() or sha256(path)!=expected_hash:
            raise ValueError('Source code differs from frozen protocol: '+name)
    if protocol['topic_rule']['threshold']!=0.5 or protocol['gate_policy']['severe_topic']!='bypass format hard gate':
        raise ValueError('Unexpected topic protocol; freeze a new study instead of editing this one.')
    if not metadata["training"].get("calibrated") or metadata["training"].get("phase") != "finetune":
        raise ValueError("A calibrated final fine-tuned checkpoint is required.")
    if metadata["thresholds"] != protocol["thresholds"]:
        raise ValueError("Frozen threshold metadata changed.")
    expected = {a["paper_id"] for a in annotations}
    if {r["paper_id"] for r in inputs} != expected or len(inputs)!=len(expected):
        raise ValueError("Annotations and model inputs differ.")
    allowed = {"paper_id","family_id","venue","year","split","manuscript_path","cfp_path","cfp_cache","rule_specs","sanitization_audit"}
    for row in inputs:
        if set(row) - allowed or row["split"] != "inference" or row["venue"] != "ICLR" or row["year"] != 2025:
            raise ValueError("Only inference-safe input fields for ICLR 2025 are permitted.")
        if row["manuscript_path"] != f"data/{row['paper_id']}.pdf":
            raise ValueError("Use neutral PDF filenames.")
    return {"state":"prepared_not_started", "total":len(inputs), "groups":dict(Counter(a["test_group"] for a in annotations)),
            "checkpoint_sha256":protocol["files"]["model/final.pt"], "thresholds":protocol["thresholds"],
            "checked_files":len(protocol["files"]),"model_forward_calls":0,"llm_requests":0,
            "limitations":protocol["limitations"]}


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(annotations, records):
    pass
    predictions = {r["paper_id"]:r for r in records}
    if len(predictions)!=len(records):
        raise ValueError("Duplicate predictions.")
    if set(predictions)-{a["paper_id"] for a in annotations}:
        raise ValueError("Prediction outside frozen cohort.")
    groups={}
    for group in GROUP_COUNTS:
        selected=[a for a in annotations if a["test_group"]==group]
        available=[(a,predictions[a["paper_id"]]) for a in selected if a["paper_id"] in predictions
                   and predictions[a["paper_id"]].get("state")=="complete"]
        neural=[r for _,r in available if r["neural_score_available"]]
        rejected=sum(r["prediction"]==0 for _,r in available)
        gate_rejected=sum(r["desk_rejected"] for _,r in available)
        groups[group]={"requested":len(selected),"completed":len(available),"failed_or_missing":len(selected)-len(available),
                       "coverage":rate(len(available),len(selected)), "final_rejected":rejected,
                       "final_rejection_rate_among_completed":rate(rejected,len(available)),
                       "hard_gate_rejected":gate_rejected,"neural_scored":len(neural),
                       "neural_rejection_rate_after_gate":rate(sum(r["prediction"]==0 for r in neural),len(neural)),
                       "topic_detection_rate":None,
                       "topic_detection_note":"Topic satisfaction exported; no independently calibrated topic detector is defined."}
        if group=="format_violation":
            counts={}
            for issue in sorted({a["issue_type"] for a in selected}):
                pairs=[(a,r) for a,r in available if a["issue_type"]==issue]
                exact=[r.get("issue_status",{}).get(issue,"unknown") for _,r in pairs]
                counts[issue]={"requested":sum(a["issue_type"]==issue for a in selected),"completed":len(pairs),
                               "verified_problem_detected":exact.count("fail"),"unknown":exact.count("unknown"),
                               "detection_rate_among_completed":rate(exact.count("fail"),len(pairs)),
                               "final_rejection_rate":rate(sum(r["prediction"]==0 for _,r in pairs),len(pairs))}
            groups[group]["issues"]=counts
        if group=="severe_topic":
            classified=[r for _,r in available if r.get("topic_prediction") is not None]
            rejected_topic=sum(r["topic_prediction"]==0 for r in classified)
            groups[group]["topic_detection_rate"]=rate(rejected_topic,len(classified))
            groups[group]["topic_classified"]=len(classified)
            groups[group]["topic_unknown"]=len(available)-len(classified)
            groups[group]["topic_detection_note"]="Format hard gate bypassed. Mean Topic satisfaction < 0.5 is the preregistered auxiliary topic rule, not a validation-calibrated acceptance threshold."
            groups[group]["acceptance_rejection_rate_without_format_gate"]=groups[group].pop("final_rejection_rate_among_completed")
            groups[group]['primary_task']='topic screening using the frozen Topic satisfaction output'
            groups[group]['auxiliary_acceptance_rejected']=groups[group].pop('final_rejected')
        if group=="in_scope_control":
            
            
            groups[group]["hard_gate_flag_rate"]=rate(gate_rejected,len(available))
            groups[group]["format_false_positive_rate"]=None
            groups[group]["format_false_positive_note"]="Gate flag rate is not a verified false-positive rate without per-rule clean labels."
            topic_controls=[r for r in neural if r.get("topic_prediction") is not None]
            groups[group]["topic_scored_controls"]=len(topic_controls)
            groups[group]["topic_false_positive_rate_on_neural_scored_controls"]=rate(
                sum(r["topic_prediction"]==0 for r in topic_controls),len(topic_controls))
            groups[group]["topic_unscored_controls"]=len(available)-len(topic_controls)
    paired=[]
    controls={a["family_id"]:a for a in annotations if a["test_group"]=="in_scope_control"}
    for a in annotations:
        if a["test_group"]!="format_violation" or a["family_id"] not in controls:
            continue
        original=predictions.get(controls[a["family_id"]]["paper_id"],{})
        derived=predictions.get(a["paper_id"],{})
        if original.get("state")==derived.get("state")=="complete":
            paired.append({"original_id":original["paper_id"],"derived_id":derived["paper_id"],
                           "family_id":a["family_id"],"issue":a["issue_type"],
                           "original_prediction":original["prediction"],"derived_prediction":derived["prediction"],
                           "new_gate_rejection":not original["desk_rejected"] and derived["desk_rejected"]})
    return {"state":"complete" if all(g["failed_or_missing"]==0 for g in groups.values()) else "partial",
            "groups":groups,"paired_original_derivative":paired,
            "acceptance_precision_recall_f1_auc":None,
            "note":"Stress-test labels describe scope/format issues, not historical binary venue decisions."}


def issue_status(gate, constraint_types, specs):
    checks={c.constraint_id:c for c in gate.checks}
    mapping={"page_violation":[],"unfinished_section":["integrity:unfinished_content"],"template_violation":[],
             "body_font_violation":[], "paper_geometry_violation":[]}
    for s in specs:
        metric=s["metric"]
        if metric in {"body_pages","main_text_pages","total_pages"}:
            mapping["page_violation"].append(s["constraint_id"])
        elif metric=="observed_body_font_sizes_pt":
            mapping["body_font_violation"].append(s["constraint_id"])
        elif metric in {"paper_sizes","page_orientations"}:
            mapping["paper_geometry_violation"].append(s["constraint_id"])
        elif "margin" in metric:
            mapping["template_violation"].append(s["constraint_id"])
    result={}
    for issue,ids in mapping.items():
        states=[checks[i].status for i in ids if i in checks]
        result[issue]="fail" if "fail" in states else "pass" if states and all(s=="pass" for s in states) else "unknown"
    return result


def predict_prepared(row, model, thresholds, device):
    import torch
    from contracts import GateResult,RuleResult
    from dataset.dataset import load_encoded,collate_papers,require_agent_parse
    from pdf_parsing.versioning import require_current_provenance,require_current_embedding
    require_current_provenance(row["provenance"],row["manuscript_path"])
    gate_data=read_json(row["gate_path"])
    gate=GateResult([RuleResult(**c) for c in gate_data["checks"]])
    record={"paper_id":row["paper_id"],"state":"complete","desk_rejected":row["desk_rejected"],
            "gate_checks":gate_data["checks"],"issue_status":issue_status(gate,{},read_json(row["rule_specs"])),
            "prediction":0,"neural_score_available":False,"score":None,"y_cons":None,"y_cont":None,
            "topic_satisfaction":[],"needs_review":gate.needs_review}
    if row["desk_rejected"]:
        return record
    paper=load_encoded(row["cache_path"])
    require_current_embedding(paper)
    require_agent_parse(paper)
    if paper.paper_id!=row["paper_id"] or paper.venue!=row["venue"]:
        raise ValueError("Embedding identity mismatch.")
    with torch.inference_mode():
        out=model(collate_papers([(paper,float('nan'))],model.venues).to(device))
        accepted,_=thresholds.decide(out)
        topics=[{"constraint_id":c["constraint_id"],"satisfaction":float(out.effective_satisfaction[0,j])}
                for j,c in enumerate(paper.metadata["constraints"]) if c["type"]=="Topic"]
        record.update(prediction=int(accepted[0]),neural_score_available=True,score=float(out.score[0]),
                      y_cons=float(out.y_cons[0]),y_cont=float(out.y_cont[0]),topic_satisfaction=topics)
        topic_score=sum(t["satisfaction"] for t in topics)/len(topics) if topics else None
        record.update(topic_score=topic_score,topic_prediction=int(topic_score>=0.5) if topic_score is not None else None)
    return record


def run(root,stage,device,retry_failed=False):
    pass
    import torch
    from train.checkpoint import load_checkpoint
    from dataset.dataset import read_manifest
    from evaluation.runner import semantic_encoder_config
    from pdf_parsing.versioning import require_current_checkpoint
    from encoders import BackboneEncoders,EncoderConfig
    from pipeline import AssessmentPipeline
    from compliance.integrity_review import VERSION as INTEGRITY_GATE_VERSION
    from .cached_client import CachedAgentClient
    from .paper_errors import fatal_resource_error
    root=Path(root).resolve()
    preflight(root)
    model,thresholds,checkpoint=load_checkpoint(root/"model/final.pt",device)
    require_current_checkpoint(checkpoint)
    frozen=read_json(root/"protocol.json")
    if asdict(thresholds)!=frozen["thresholds"]:
        raise ValueError("Actual checkpoint thresholds differ from protocol.")
    rows=read_manifest(root/"inputs.json")
    cache=root/"runtime/cache";cache.mkdir(parents=True,exist_ok=True)
    binding={'protocol_sha256':sha256(root/'protocol.json'), 'integrity_gate_version': INTEGRITY_GATE_VERSION}
    binding_path=root/'runtime/binding.json'
    if binding_path.exists() and read_json(binding_path)!=binding:
        raise ValueError('Runtime belongs to a different frozen protocol.')
    write_json(binding_path,binding)
    prior=read_json(cache/"prepared.json") if (cache/"prepared.json").exists() else []
    prepared={r["paper_id"]:r for r in prior}
    record_path=root/"runtime/predictions.json"
    records={r["paper_id"]:r for r in read_json(record_path)} if record_path.exists() else {}
    if set(prepared)-{r["paper_id"] for r in rows} or set(records)-{r["paper_id"] for r in rows}:
        raise ValueError("Runtime output contains a different cohort.")
    config=EncoderConfig(**{**checkpoint["training"]["encoder_config"],"device":device,"local_files_only":True})
    client=None
    pipelines={}
    annotations={a["paper_id"]:a for a in read_json(root/"annotations.json")}
    def persist(state,current=None):
        write_json(cache/"prepared.json",[prepared[r["paper_id"]] for r in rows if r["paper_id"] in prepared])
        write_json(record_path,[records[r["paper_id"]] for r in rows if r["paper_id"] in records])
        write_json(root/"runtime/status.json",{"state":state,"stage":stage,"total":len(rows),"prepared":len(prepared),
                   "predicted":sum(r.get("state")=="complete" for r in records.values()),"current_paper":current,"updated":time.time()})
    persist("running")
    try:
        for i,row in enumerate(rows,1):
            pid=row["paper_id"]
            if records.get(pid,{}).get("state")=="failed" and not retry_failed:
                continue
            try:
                if pid not in prepared:
                    if stage=="predict":
                        raise ValueError("Feature preparation missing; run the prepare stage first.")
                    
                    
                    pdf_cache=root/'runtime/pdf_cache'
                    logs=root/'runtime/native_parse_logs';logs.mkdir(exist_ok=True)
                    with (logs/(pid+'.log')).open('w',encoding='utf-8') as stream:
                        subprocess.run([sys.executable,'-m','experiments.constraint_suite','precache',
                            '--pdf',row['manuscript_path'],'--paper-id',pid,'--cache-dir',str(pdf_cache)],
                            cwd=str(Path(__file__).resolve().parents[1]),
                            env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
                            stdout=stream,stderr=subprocess.STDOUT,timeout=420,check=True)
                    
                    
                    hard_gate=(annotations[pid]["test_group"]!="severe_topic") and checkpoint["training"].get("hard_gate_enabled",True)
                    if hard_gate not in pipelines:
                        if client is None:client=CachedAgentClient(root/"runtime/agent_response_cache")
                        encoder=next(iter(pipelines.values())).encoder if pipelines else BackboneEncoders(config)
                        pipelines[hard_gate]=AssessmentPipeline(encoder,client=client,hard_gate_enabled=hard_gate)
                    pipeline=pipelines[hard_gate]
                    parse_cache=cache/(pid+".parsing.json")
                    request=dict(row)
                    request['pdf_cache_dir']=str(pdf_cache)
                    if parse_cache.exists():request["manuscript_cache"]=str(parse_cache)
                    prepared[pid]=pipeline.prepare(request,cache,teacher=False,manuscript_mode="agent")[0]
                if stage!="prepare" and records.get(pid,{}).get("state")!="complete":
                    p=prepared[pid]
                    
                    from pdf_parsing.versioning import require_current_provenance
                    require_current_provenance(p["provenance"],p["manuscript_path"])
                    if p["provenance"]["manuscript_sha256"]!=sha256(row["manuscript_path"]):
                        raise ValueError("Prepared source changed.")
                    if not p["desk_rejected"]:
                        from dataset.dataset import load_encoded
                        cached=load_encoded(p["cache_path"])
                        if semantic_encoder_config(cached.metadata["encoder_config"])!=semantic_encoder_config(asdict(config)):
                            raise ValueError("Backbone configuration changed.")
                    records[pid]=predict_prepared(p,model,thresholds,device)
            except Exception as exc:
                if fatal_resource_error(exc):raise
                records[pid]={"paper_id":pid,"state":"failed","error":type(exc).__name__+": "+str(exc)}
            persist("running",pid)
            print(json.dumps({"stage":stage,"progress":[i,len(rows)],"paper_id":pid,
                              "state":records.get(pid,{}).get("state","prepared")}),flush=True)
        if stage!="prepare":
            write_json(root/"runtime/group_results.json",summarize(read_json(root/"annotations.json"),list(records.values())))
        persist("prepared" if stage=="prepare" else "complete" if all(r.get("state")=="complete" for r in records.values()) and len(records)==len(rows) else "partial")
    finally:
        for pipeline in pipelines.values():pipeline.close()
        if client is not None:client.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    v=sub.add_parser("validate",help="Check preparation only; no model/LLM calls")
    v.add_argument("--suite",required=True);v.add_argument("--out")
    r=sub.add_parser("run",help="Explicit future execution; never invoked during deployment")
    r.add_argument("--suite",required=True);r.add_argument("--stage",choices=["prepare","predict","all"],required=True)
    r.add_argument("--device",default="cpu");r.add_argument("--retry-failed",action="store_true")
    c=sub.add_parser('precache',help=argparse.SUPPRESS)
    c.add_argument('--pdf',required=True);c.add_argument('--paper-id',required=True);c.add_argument('--cache-dir',required=True)
    a=parser.parse_args(argv)
    if a.command=="validate":
        result=preflight(a.suite)
        if a.out:write_json(a.out,result)
        print(json.dumps(result,ensure_ascii=True,indent=2))
    elif a.command=='precache':
        from pdf_parsing.prediction_cache import parse_prediction
        _,_,audit=parse_prediction(a.pdf,a.paper_id,cache_dir=a.cache_dir)
        print(json.dumps(audit,ensure_ascii=True))
    else:run(a.suite,a.stage,a.device,a.retry_failed)


if __name__=="__main__":main()
