




from bisect import bisect_right
from collections import defaultdict
import hashlib,json,re
from pathlib import Path

PRIVATE=re.compile(r"^(?:acknowledg(?:e)?ments?(?:(?: and | & )(?:disclosure of )?funding)?|funding(?: .+)?|authors?[’']? contributions?(?: statement)?|author information|author biographies?|credit authorship contribution statement|conflicts? of interest(?: statement)?|competing interests(?: statement)?|declarations?|disclosure(?: statement)?)$",re.I)
PUBLIC=re.compile(r'^(?:abstract|introduction|references|bibliography|appendix(?: .+)?|appendices(?: .+)?|supplementary materials?|reproducibility(?: statement)?|ethics?(?: statement)?|code of ethics)$',re.I)
NUMBER=re.compile(r'^(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?$')
COMBINED=re.compile(r'^(?P<number>\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s+(?P<title>.+)$')


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def title(text):
    text=text.strip().strip('.: ')
    m=COMBINED.match(text)
    return m.group('title').strip('.: ') if m else text


def boundaries(lines,body_font):
    pass
    result=[]
    for line in lines:
        text=line['text'].strip();name=title(text)
        if not line.get('masked'):continue
        if PRIVATE.fullmatch(name):
            result.append({'y':line['bbox'][1]-1,'private':True,'text':text});continue
        if len(name)>110 or len(name.split())>12 or len(name)<3:continue
        if name.endswith(('.',',',';')) and len(name.split())>5:continue
        marker=bool(COMBINED.match(text))
        if not marker:
            marker=any(NUMBER.fullmatch(x['text'].strip()) and x['bbox'][0]<line['bbox'][0]
                       and abs(x['bbox'][1]-line['bbox'][1])<2 for x in lines)
        strong_font=line['font']>=max(8.,body_font*1.06)
        from agent_parsing.document import END_STATEMENT_HEADING
        if strong_font and (marker or PUBLIC.fullmatch(name) or END_STATEMENT_HEADING.fullmatch(name)):
            result.append({'y':line['bbox'][1]-1,'private':False,'text':text,'numbered':marker})
    return result


def plan_private_masks(pages,events):
    pass
    changes=[];private_seen=False
    for page_number,data in sorted(pages.items()):
        for boundary in boundaries(data['lines'],data['body_font']):
            if boundary['private']:private_seen=True
            
            if private_seen:changes.append({**boundary,'page':page_number})
    changes.sort(key=lambda x:(x['page'],x['y'],not x['private']))
    keys=[(x['page'],x['y']) for x in changes];omitted=[];kept=[];crossing=[]
    for event in events:
        if event['rule']!='private_section':kept.append(event);continue
        page=event['page'];box=event['bbox'];position=bisect_right(keys,(page,(box[1]+box[3])/2))-1
        if any(p==page and box[1]+1<y<box[3]-1 for p,y in keys):crossing.append(event)
        if position>=0 and not changes[position]['private']:omitted.append(event)
        else:kept.append(event)
    return {'kept':kept,'omitted':omitted,'boundaries':changes,'crossing':crossing,'confirmed_private':private_seen}


def audit_input(row,folder):
    import pymupdf
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if not row.get('sanitization_audit'):
        return {'state':'needs_review','reason':'No sanitization audit is available','row':dict(row,input_quality_hold=True)}
    audit=json.loads(Path(row['sanitization_audit']).read_text(encoding='utf-8'))
    expected=row.get('expected_source_sha256') or row.get('sanitized_sha256') or audit.get('sanitized_sha256')
    if audit.get('sanitized_sha256')!=expected:raise ValueError('Input and sanitization audit hashes disagree')
    row=dict(row,expected_source_sha256=expected)
    private=defaultdict(list)
    for e in audit.get('events',[]):
        if e['rule']=='private_section':private[e['page']].append(e)
    if not private:return {'state':'unchanged','row':row,'private_pages':0,'scope':'legacy private-section audit'}
    if not row.get('original_path') or not Path(row['original_path']).is_file():
        return {'state':'needs_review','reason':'Original PDF is unavailable for private-section verification','row':dict(row,input_quality_hold=True)}
    if digest(row['manuscript_path'])!=expected:raise ValueError('Source input changed since freezing')
    target=folder/'manuscript.pdf';saved_audit=folder/'sanitization.json'
    if target.exists() and saved_audit.exists():
        saved=json.loads(saved_audit.read_text(encoding='utf-8'));repair=saved.get('repair',{})
        if repair.get('old_input_sha256')!=expected or digest(target)!=saved.get('sanitized_sha256'):
            raise ValueError('Saved repair failed integrity verification')
        if digest(row['original_path'])!=repair.get('original_sha256'):raise ValueError('Original PDF changed after repair')
        return {'state':'repaired','row':dict(row,manuscript_path=str(target.resolve()),sanitization_audit=str(saved_audit.resolve()),
            expected_source_sha256=saved['sanitized_sha256'],sanitized_sha256=saved['sanitized_sha256'],input_repair='Confirmed scientific section restored after legacy private masks'),
            'recovered_saved_repair':True,'original_sources_unchanged':True}
    pages={};severe=[]
    with pymupdf.open(row['original_path']) as raw,pymupdf.open(row['manuscript_path']) as clean:
        if len(raw)!=len(clean):raise ValueError('Original and sanitized page counts differ')
        for number,ev in private.items():
            p=raw[number-1];boxes=[pymupdf.Rect(e['bbox']) for e in ev];lines=[];sizes=[]
            for block in p.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    spans=line['spans'];text=''.join(s['text'] for s in spans).strip()
                    if not text:continue
                    size=max(s['size'] for s in spans)
                    if len(text)>35 and size>8:sizes.extend([size]*min(len(text),150))
                    lines.append({'text':text,'bbox':list(line['bbox']),'font':size,
                                  'masked':any(pymupdf.Rect(line['bbox']).intersects(b) for b in boxes)})
            sizes.sort();font=sizes[len(sizes)//2] if sizes else 10.
            original_length=len(p.get_text());clean_length=len(clean[number-1].get_text())
            if original_length>500 and clean_length<.25*original_length:severe.append(number)
            pages[number]={'lines':lines,'body_font':font,'original_characters':original_length,'sanitized_characters':clean_length}
        plan=plan_private_masks(pages,audit['events'])
        ambiguous=bool(plan['crossing']) or not plan['confirmed_private']
        for data in pages.values():
            if any(x['masked'] and PRIVATE.fullmatch(title(x['text'])) and x['font']<data['body_font']*.9 for x in data['lines']):
                ambiguous=True
        
        for number,data in pages.items():
            if number not in severe:continue
            for line in data['lines']:
                if line['masked'] and COMBINED.match(line['text']) and not PRIVATE.fullmatch(title(line['text'])):
                    prior=[b for b in plan['boundaries'] if (b['page'],b['y'])<=(number,line['bbox'][1])]
                    still_private=not prior or prior[-1]['private']
                    if still_private and line['font']<data['body_font']*1.06 and len(line['text'].split())<10 and line['text'].isupper():ambiguous=True
        summary={'private_pages':len(private),'severe_text_loss_pages':severe,'boundaries':plan['boundaries'],
                 'omitted_erroneous_redactions':len(plan['omitted']),'crossing_redactions':len(plan['crossing'])}
        if ambiguous:
            return {'state':'needs_review','reason':'Private/public section boundary is uncertain','row':dict(row,input_quality_hold=True),**summary}
        if not plan['omitted']:
            return {'state':'unchanged','row':row,**summary}
        original_sha=digest(row['original_path'])
        if row.get('original_sha256') and original_sha!=row['original_sha256']:raise ValueError('Original PDF hash changed')
        if target.exists():
            
            if target.resolve() in {Path(row['manuscript_path']).resolve(),Path(row['original_path']).resolve()}:raise ValueError('Repair target overlaps input')
            import time
            target.rename(folder/('incomplete_repair_'+str(time.time_ns())+'.pdf'))
        for e in plan['kept']:raw[e['page']-1].add_redact_annot(pymupdf.Rect(e['bbox']),fill=(1,1,1))
        for p in raw:p.apply_redactions(images=0,graphics=0,text=0)
        raw.save(target,garbage=4,deflate=True)
    sha=digest(target);new_audit={**audit,'sanitized_sha256':sha,'events':plan['kept'],
        'repair':{'method':'restore existing masks after confirmed public headings','old_input':row['manuscript_path'],
                  'old_input_sha256':expected,'original_sha256':original_sha,**summary}}
    new_audit_path=folder/'sanitization.json';new_audit_path.write_text(json.dumps(new_audit,ensure_ascii=False,indent=2),encoding='utf-8')
    repaired=dict(row,manuscript_path=str(target.resolve()),sanitization_audit=str(new_audit_path.resolve()),
                  expected_source_sha256=sha,sanitized_sha256=sha,input_repair='Confirmed scientific section restored after legacy private masks')
    if digest(row['manuscript_path'])!=expected or digest(row['original_path'])!=original_sha:raise ValueError('Source changed during repair')
    return {'state':'repaired','row':repaired,**summary,'original_sources_unchanged':True}
