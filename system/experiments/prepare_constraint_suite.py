




import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import zipfile

from .constraint_suite_data import (read_json,write_json,sha256,neutral_id,seen_identifiers,
    copy_verified,pdf_facts,construct_variant,build_inputs,validate_annotations,GROUP_COUNTS,ISSUES)


def prepare_controls(root, pool_path, checkpoint_metadata, old_test_path):
    root=Path(root).resolve()
    output=root/"controls_stage"
    if (output/"annotations.json").exists():
        raise ValueError("Control preparation already exists; preserve it and use a new directory.")
    pool=read_json(pool_path)
    metadata=read_json(checkpoint_metadata)
    seen,families=seen_identifiers(metadata)
    
    
    old_run=Path(old_test_path).resolve().parent
    for name in ("basic.json","finetune.json","test.json"):
        if (old_run/name).exists():
            for r in read_json(old_run/name):
                seen.add(r["paper_id"]);families.add(r["family_id"])
    candidates=[r for r in pool if r["year"]==2025 and r["label"]==1
                and r["paper_id"] not in seen and r["family_id"] not in families]
    random.Random(42).shuffle(candidates)
    archives=Path(pool_path).resolve().parent/"archived_unused_derivatives"
    archive_index={}
    for path in sorted(archives.glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if member.lower().endswith('.pdf'):
                    archive_index[Path(member).name]=(path,member)
    annotations=[];exclusions=[];source_rows={}
    for attempted,r in enumerate(candidates,1):
        if len(annotations)==200:break
        pid=neutral_id(r["paper_id"])
        dest=output/"data"/(pid+".pdf")
        dest.parent.mkdir(parents=True,exist_ok=True)
        try:
            source=Path(r["manuscript_path"])
            if dest.exists() and sha256(dest)==r['sanitized_sha256']:pass
            elif source.exists():copy_verified(source,dest)
            else:
                archive,member=archive_index[source.name]
                with zipfile.ZipFile(archive) as z, z.open(member) as reader, dest.open('wb') as writer:
                    shutil.copyfileobj(reader,writer)
                if sha256(dest)!=r["sanitized_sha256"]:raise ValueError("Archived source digest mismatch.")
            facts=pdf_facts(dest)
            if not facts["abstract_on_first_page"] or not facts["references"]:
                raise ValueError("Abstract or References boundary unavailable.")
            if not 6<=facts["references"][0]["body_pages_upper_bound"]<=10:
                raise ValueError("Conservative pre-model body-length QC failed.")
            if facts["text_chars"]<10000:raise ValueError("Insufficient extractable scientific text.")
            audit=read_json(r["sanitization_audit"])
            if audit["sanitized_sha256"]!=sha256(dest):raise ValueError("Sanitization audit mismatch.")
            write_json(output/"audit"/(pid+".sanitization.json"),audit)
            annotations.append({"paper_id":pid,"family_id":r["family_id"],"source_paper_id":r["paper_id"],
                "test_group":"in_scope_control","topic_label":"in_scope","issue_type":None,
                "title":r["title"],"source":"ICLR2025 accepted; provided metadata",
                "historical_acceptance_label":1,"prepared_pdf_sha256":sha256(dest),
                "original_pdf_sha256":r["original_sha256"],
                "topic_review":{"status":"ICLR accepted-paper provenance; no prediction-based selection"},
                "format_status":"ICLR layout and length QC; complete per-rule compliance not independently certified",
                "layout_qc":{k:v for k,v in facts.items() if k!='full_text'}})
            source_rows[pid]=r
            if len(annotations)%25==0:print(json.dumps({"prepared_controls":len(annotations)}),flush=True)
        except Exception as exc:
            exclusions.append({"source_paper_id":r["paper_id"],"reason":type(exc).__name__+": "+str(exc)})
        if attempted%25==0:
            write_json(output/'selection_progress.json',{'attempted':attempted,'controls':len(annotations),'exclusions':exclusions})
            print(json.dumps({'attempted':attempted,'controls':len(annotations),'last_error':exclusions[-1] if exclusions else None}),flush=True)
    if len(annotations)!=200:
        write_json(output/"failed_control_selection.json",{"selected":len(annotations),"exclusions":exclusions})
        raise ValueError("Insufficient independently held-out control PDFs.")
    
    
    used=set();variants=[];construction_failures=[]
    for issue in ISSUES:
        count=0
        for a in annotations:
            if count==25:break
            if a["family_id"] in used:continue
            pid=neutral_id(a["source_paper_id"],issue)
            dest=output/"data"/(pid+".pdf")
            try:
                evidence=construct_variant(output/"data"/(a["paper_id"]+".pdf"),dest,issue)
                write_json(output/"audit"/(pid+".construction.json"),evidence)
                audit=read_json(output/"audit"/(a["paper_id"]+".sanitization.json"))
                audit["sanitized_sha256"]=sha256(dest)
                audit["derivation"]={"source_id":a["paper_id"],"source_sha256":a["prepared_pdf_sha256"],"issue":issue}
                if issue=="page_violation":
                    boundary=evidence["reference_boundary_before"]["page_index"]+1
                    for e in audit.get("events",[]):
                        if e.get("page",0)>=boundary:e["page"]+=evidence["inserted_pages"]
                write_json(output/"audit"/(pid+".sanitization.json"),audit)
                variants.append({**a,"paper_id":pid,"test_group":"format_violation","issue_type":issue,
                    "prepared_pdf_sha256":sha256(dest),"historical_acceptance_label":None,
                    "paired_original_id":a["paper_id"],"format_status":"synthetic perturbation verified independently of predictions",
                    "construction_evidence":f"audit/{pid}.construction.json",
                    "issue_authority":"CFP main-text maximum 10" if issue=="page_violation" else
                        "template overflow stress; no executable margin adapter in the frozen model" if issue=="template_violation" else
                        "system completeness policy" if issue=="unfinished_section" else
                        "structural completeness perturbation; not asserted as a CFP mandatory section"})
                used.add(a["family_id"]);count+=1
            except Exception as exc:
                construction_failures.append({"source_id":a["paper_id"],"issue":issue,"reason":str(exc)})
        print(json.dumps({"constructed_issue":issue,"count":count}),flush=True)
        if count!=25:
            write_json(output/"construction_failures.json",construction_failures)
            raise ValueError("Insufficient successfully constructed category: "+issue)
    write_json(output/"annotations.json",annotations+variants)
    write_json(output/"selection_audit.json",{"candidate_count":len(candidates),"controls":200,"variants":100,
        "variant_counts":dict(Counter(a['issue_type'] for a in variants)),"excluded":exclusions,
        "construction_failures":construction_failures,"excluded_seen_count":len(seen),
        "selection":"seed42; model-output independent; excludes old training, validation and test"})


def freeze(root, topic_stage, checkpoint, metadata_path, cfp_dir):
    root=Path(root).resolve()
    suite=root/"suite"
    if (suite/"protocol.json").exists():raise ValueError("Frozen bundle exists; do not overwrite.")
    topics=read_json(Path(topic_stage)/"annotations.json")
    controls=read_json(root/"controls_stage/annotations.json")
    metadata=read_json(metadata_path)
    annotations=topics+controls
    validate_annotations(annotations,metadata)
    for stage,rows in ((Path(topic_stage),topics),(root/"controls_stage",controls)):
        for a in rows:
            copy_verified(stage/"data"/(a['paper_id']+'.pdf'),suite/"data"/(a['paper_id']+'.pdf'))
            for file in (stage/"audit").glob(a['paper_id']+'.*'):
                copy_verified(file,suite/"audit"/file.name)
            if a.get('preserved_published_original'):
                copy_verified(stage/a['preserved_published_original'],suite/a['preserved_published_original'])
    for name in ('cfp_ICLR_2025.txt','constraints_ICLR_2025.json','iclr2025_main_text.json'):
        copy_verified(Path(cfp_dir)/name,suite/'cfp'/name)
    copy_verified(checkpoint,suite/'model/final.pt')
    copy_verified(metadata_path,suite/'model/metadata.json')
    write_json(suite/'annotations.json',annotations)
    write_json(suite/'inputs.json',build_inputs(annotations,suite))
    files={str(p.relative_to(suite)).replace('\\','/'):sha256(p) for p in suite.rglob('*') if p.is_file()}
    code_root=Path(__file__).resolve().parents[1]
    code_files={str(p.relative_to(code_root)).replace('\\','/'):sha256(p) for p in code_root.rglob('*.py')
                if '__pycache__' not in p.parts}
    protocol={"schema_version":1,"study":"ICLR frozen model: severe scope and paired format stress test",
        "state":"prepared_not_started","expected_groups":GROUP_COUNTS,"seed":42,
        "target_venue":"ICLR","target_year":2025,"thresholds":metadata['thresholds'],"files":files,"code_files":code_files,
        "training":False,"teachers":False,"threshold_search":False,"language_reports":False,
        "gate_policy":{"severe_topic":"bypass format hard gate","format_violation":"checkpoint policy","in_scope_control":"checkpoint policy"},
        "topic_rule":{"score":"mean Topic effective_satisfaction","threshold":0.5,"in_scope_operator":">=",
            "status":"a priori auxiliary rule; not acceptance calibration","unknown":"no topic constraint or preparation failure"},
        "source_model":"second-round calibrated legacy-head model, not the untrained learned-head revision",
        "limitations":["Published source layouts retained; sanitized prediction copies remove explicit identity/status cues.",
            "Full-model topic satisfaction can depend on other constraints; format-gate bypass is not a topic-only network ablation.",
            "Cross-source formatting and writing-style differences can remain.",
            "Scope labels have single-agent content review, not independent human annotation.",
            "No executable margin or missing-section CFP adapter in the frozen model; report unknown rather than inventing a rule.",
            "Original controls have layout QC, not a full independent format-compliance certificate.",
            "Synthetic structure cases are completeness perturbations, not historical rejection labels.",
            "Old test papers are conservatively excluded; metrics describe this stress-test cohort only."]}
    write_json(suite/'protocol.json',protocol)
    print(json.dumps({"suite":str(suite),"groups":GROUP_COUNTS,"files":len(files)}))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('controls')
    for n in ('root','pool','metadata','old-test'):c.add_argument('--'+n,required=True)
    f=sub.add_parser('freeze')
    for n in ('root','topic-stage','checkpoint','metadata','cfp-dir'):f.add_argument('--'+n,required=True)
    a=p.parse_args(argv)
    if a.command=='controls':prepare_controls(a.root,a.pool,a.metadata,a.old_test)
    else:freeze(a.root,a.topic_stage,a.checkpoint,a.metadata,a.cfp_dir)


if __name__=='__main__':main()
