
import re
from .policy import STATUS,IDENTITY,PRIVATE_HEADING,EMAIL,URL,ANON_RESOURCE


def detect_identity_artifacts(pdf):
    artifacts=[];private=False;references=False
    for pi,page in enumerate(pdf):
        lines=[]
        for block in page.get_text('dict',flags=195)['blocks']:
            for line in block.get('lines',[]):
                spans=line.get('spans',[]);text=''.join(s['text'] for s in spans).strip()
                if text:lines.append({'text':text,'bbox':list(line['bbox']),
                                      'font':max(s['size'] for s in spans)})
        
        
        lines.sort(key=lambda x:(x['bbox'][1],x['bbox'][0]))
        abstract=next((x for x in lines if re.match(r'^abstract\s*(?:[.:]|$)',x['text'],re.I)),None) if pi==0 else None
        if pi==0 and abstract is None:
            abstract=next((x for x in lines if re.fullmatch(r'(?:1[.\s]*)?introduction\s*[.:]?',x['text'],re.I)),None)
        if pi==0 and abstract is None:
            raise ValueError('No reliable first-page Abstract/Introduction boundary; inspect this PDF before acceptance prediction.')
        if pi==0 and abstract is not None:
            
            artifacts.append({'page':1,'kind':'prediction_front_band','text':'front matter',
                              'bbox':[0,0,page.rect.width,max(0,abstract['bbox'][1]-1)],'redact_images':True})
        seeds=[]
        for index,line in enumerate(lines):
            text=line['text'];box=line['bbox'];reason=None
            title=re.sub(r'^\d+(?:\.\d+)*\s+','',text).strip()
            if abstract and box[3]<=abstract['bbox'][1]+1:
                reason='prediction_front_matter'
            if re.fullmatch(r'(?:references|bibliography)\s*[.:]?',title,re.I):references=True;private=False
            elif re.match(r'^(appendix|appendices)\b',title,re.I):references=False;private=False
            if PRIVATE_HEADING.fullmatch(title):private=True;reason='prediction_private_section'
            elif private:
                if re.match(r'^(?:\d+(?:\.\d+)*\s+[A-Z]|ETHICS|REPRODUCIBILITY|CODE OF ETHICS)',text):private=False
                else:reason='prediction_private_section'
            if not references and IDENTITY.search(text) and (line['font']<=9.5 or re.match(r'^\s*[*∗†‡]',text) or box[1]>.88*page.rect.height):
                reason='prediction_identity_footnote';seeds.append(index)
            if reason:
                artifacts.append({'page':pi+1,'kind':reason,'text':text,'bbox':box,'redact_images':True});continue
            if not references:
                for pattern,kind in [(STATUS,'prediction_publication_status'),(EMAIL,'prediction_email'),(URL,'prediction_link'),(ANON_RESOURCE,'prediction_resource_status')]:
                    for match in pattern.finditer(text):
                        for rect in page.search_for(match.group(),clip=box):
                            artifacts.append({'page':pi+1,'kind':kind,'text':match.group(),'bbox':list(rect),'redact_images':True})
                if re.match(r'^https?\s*:\s*$',text,re.I) or re.match(r'^//(?:anonymous\.|github\.|gitlab\.)',text,re.I):
                    artifacts.append({'page':pi+1,'kind':'prediction_wrapped_link','text':text,'bbox':box,'redact_images':True})
        
        
        for index in seeds:
            seed=lines[index]
            if seed['font']>9.5:continue
            for direction in (-1,1):
                prev=seed
                for j in range(index+direction,len(lines) if direction>0 else -1,direction):
                    x=lines[j]
                    gap=max(0,max(x['bbox'][1],prev['bbox'][1])-min(x['bbox'][3],prev['bbox'][3]))
                    if x['font']>seed['font']+.6 or gap>5 or abs(x['bbox'][0]-seed['bbox'][0])>35:break
                    if re.match(r'^(?:references|appendix|\d+\s+[A-Z])',x['text'],re.I):break
                    artifacts.append({'page':pi+1,'kind':'prediction_identity_footnote','text':x['text'],'bbox':x['bbox'],'redact_images':True});prev=x
    unique={}
    for x in artifacts:unique.setdefault((x['page'],tuple(x['bbox'])),x)
    return list(unique.values())
