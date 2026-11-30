




import copy
from dataclasses import replace
import json,re

POLICY_VERSION = "scientific-content-v1-20261101"
CATEGORIES = frozenset({"topic","research_problem","contribution","method","dataset","baseline",
                       "experimental_setup","reported_result","ablation","limitation",
                       "section_structure","reproducibility"})
TYPES = frozenset({"Topic","Structure","Experiment","Quality"})
PRIVATE_HEADING = re.compile(r"^(?:\d+[.\s]*)?(?:acknowledg(?:e)?ments?(?: and (?:disclosure of )?funding)?|funding(?: statement)?|author contributions?|author information|author biographies?)\s*[.:]?$",re.I)
STATUS = re.compile(r"under\s+review\s+as\s+a\s+(?:conference|workshop)\s+paper[^\n]*|published\s+as\s+(?:a\s+)?(?:conference|workshop)\s+paper[^\n]*|paper\s+under\s+double[ -]blind\s+review|^\s*(?:anonymous\s+authors?|under\s+(?:double[ -]blind\s+)?review)\s*$|(?:this\s+(?:paper|manuscript)|our\s+paper)\s+(?:is|was|has\s+been)\s+(?:accepted|rejected|published)[^\n.]*|\bcamera[ -]ready\s+(?:version|paper|manuscript)\b|^\s*(?:accepted|rejected)\s+(?:at|by|for|to)\s+(?:ICLR|NeurIPS|ICML|ACL)\b[^\n]*",re.I)
IDENTITY = re.compile(r"\b(?:co[ -])?corresponding\s+authors?\b|\bco[ -]first\s+authors?\b|^\s*[*∗†‡\d.\s]*(?:equal\s+(?:contributions?|advising)(?=\s*(?:[.,;:()]|$))|these authors contributed equally|work (?:done|performed) (?:during|while|at)|intern(?:ship)? at)\b|通讯作者|共同第一作者",re.I)
META_NAME = re.compile(r"(?:^|_)(?:is_anonymous|has_author_names|real_author_names|authors_present|author_names?|author_identity|author_affiliations?|author_information|author_list|anonymity_cues|anonymity_status|manuscript_anonymity|anonymous_authors?|anonymous_submission|has_line_numbers|line_numbers?(?:_present)?|line_numbering|review_line_numbers|is_published|published_status|publication_status|publication_stage|acceptance_status|acceptance_decision|paper_status|submission_status|review_status|camera_ready)(?:_|$)")
FEATURE_CUE = re.compile(r"(?:paper|manuscript|submission)\s+(?:is|was|appears|remains)\s+(?:not\s+)?anonym(?:ous|ized|ised)|(?:paper|manuscript|submission|margins?).{0,45}\bline\s+numbers?\b|\bline\s+numbers?\s+(?:are\s+)?(?:present|absent|shown|displayed)|\breal\s+author\s+names?\b|\bauthor\s+(?:identity|names?|affiliations?)\b",re.I)
EMAIL = re.compile(r"[\w.+-]+\s*@\s*[\w.-]+\.[A-Za-z]{2,}")
URL = re.compile(r"(?:https?\s*:\s*/\s*/|www\.)[^\s<>]+|\b(?:github|gitlab|openreview|anonymous\.4open)\.(?:com|net|org|science)(?:/[^\s<>]*)?",re.I)
ANON_RESOURCE = re.compile(r"\b(?:anonym(?:ous|ized|ised))\s+(?=(?:source\s+)?(?:code|repository|repo|link|implementation)\b)",re.I)


def normalized_name(name):
    name=re.sub(r"([a-z])([A-Z])",r"\1_\2",str(name))
    return re.sub(r"[^a-z0-9]+","_",name.lower()).strip("_")


def forbidden_feature(feature):
    category=getattr(feature,"category","unspecified")
    if feature.type not in TYPES or not isinstance(category,str) or category not in CATEGORIES:
        return True
    if META_NAME.search(normalized_name(feature.name)) or re.search(
        r"匿名(?:性|状态|情况)?|(?:真实)?作者(?:姓名|身份|名单)|发表状态|是否(?:已)?发表|行号",feature.name):
        return True
    if normalized_name(feature.name) in {"anonymous","anonymity","authors","author","published","publication","line_numbers",
                                          "authorship","has_authors","author_count","named_authors","review_mode"}:
        return True
    def forbidden_key(value):
        if isinstance(value,dict):
            return any(META_NAME.search(normalized_name(k)) or forbidden_key(v) for k,v in value.items())
        if isinstance(value,(list,tuple)):
            return any(forbidden_key(v) for v in value)
        return False
    if forbidden_key(feature.value):return True
    text=json.dumps(feature.value,ensure_ascii=False)
    if re.search(r"\b(?:named|identified|non[ -]anonymous)\s+authors?\b|\bauthors?\s+(?:are|is|remain|appear)\s+(?:not\s+)?anonymous\b|\b(?:anonymity|publication|submission|review)\s+status\b",text,re.I):
        return True
    if any(p.search(text) for p in (STATUS,IDENTITY,FEATURE_CUE,EMAIL,URL)):
        return True
    for e in feature.evidence:
        if e.kind=="metadata":return True
        if e.kind in {"quote","identifier"} and not isinstance(e.quote,str):return True
        if e.kind in {"quote","identifier"} and any(p.search(e.quote or "") for p in (STATUS,IDENTITY,FEATURE_CUE,EMAIL,URL)):
            return True
    return False


def prediction_features(features):
    return [f for f in features if not forbidden_feature(f)]


def excluded_constraint(c):
    text=c.description
    if STATUS.search(text) or FEATURE_CUE.search(text):return True
    return c.type in {"Format","Structure"} and bool(re.search(
        r"anonym(?:ity|ous|ized|ised)|double[ -]blind|author.{0,20}(?:name|identit|affiliat)|line\s*(?:number|numbering)|numbered\s+lines",text,re.I))


def clean_fragment(text, references=False):
    pass
    if not references and IDENTITY.search(text):
        return ""
    if not references:
        text=STATUS.sub("",text)
        text=EMAIL.sub("",text);text=URL.sub("",text)
        text=re.sub(r"(?im)^\s*//(?:anonymous\.|github\.|gitlab\.)\S*","",text)
        text=ANON_RESOURCE.sub("",text)
    return text.strip()


def prediction_source(document):
    pass
    if document.metadata.get("prediction_policy_version")==POLICY_VERSION:
        return document
    if str(document.source_path).lower().endswith(".pdf"):
        from pathlib import Path
        if Path(document.source_path).is_file():
            from pdf_parsing.prediction_cache import parse_prediction
            from agent_parsing.document import source_from_parsed
            _,parsed,_=parse_prediction(document.source_path,document.document_id)
            return prediction_source(source_from_parsed(parsed))
    
    start=next((i for i,s in enumerate(document.spans) if re.fullmatch(r"abstract\s*[.:]?",s.text.strip(),re.I)),0)
    result=[];private=False;references=False
    for s in document.spans[start:]:
        title=re.sub(r"^\d+(?:\.\d+)*\s+","",s.text.strip())
        if s.is_heading and re.match(r"^(references|bibliography)\b",title,re.I):references=True;private=False
        if s.is_heading and re.match(r"^(appendix|appendices)\b",title,re.I):references=False;private=False
        if PRIVATE_HEADING.fullmatch(title):private=True;continue
        if private and s.is_heading:private=False
        if private:continue
        text=clean_fragment(s.text,references)
        if text:result.append(replace(s,text=text))
    return replace(document,spans=result,metadata={"preprocessing_version":document.metadata.get("preprocessing_version","plain-text-v1"),
                                                  "prediction_policy_version":POLICY_VERSION})


def filter_manuscript(manuscript):
    result=copy.deepcopy(manuscript);result.features=prediction_features(result.features)
    result.metadata={"prediction_policy_version":POLICY_VERSION}
    return result


def measurement_source(document):
    pass
    start=next((i for i,s in enumerate(document.spans) if re.fullmatch(r"abstract\s*[.:]?",s.text.strip(),re.I)),0)
    return replace(document,spans=[s for s in document.spans[start:] if not STATUS.search(s.text) and not IDENTITY.search(s.text)])
