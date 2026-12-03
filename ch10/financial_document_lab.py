"""Synthetic, template-bounded raster document assistant; no LLM or payment access.
Requires Pillow, Tesseract 5 with English data and DejaVu Sans. Run from any cwd.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from decimal import Decimal
import hashlib, io, json, re, subprocess, tempfile, random, platform

ROOT = Path(__file__).resolve().parent
def _find_dejavu_font() -> str:
    candidates = [
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
        Path('/System/Library/Fonts/Supplemental/Arial.ttf'),
    ]
    try:
        import matplotlib
        candidates.insert(1, Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf')
    except Exception:
        pass
    for c in candidates:
        if c.exists():
            return str(c)
    return 'DejaVuSans.ttf'
FONT = _find_dejavu_font()
BOX = {'unit': (35,65,660,120), 'h0': (350,145,560,205), 'h1': (650,145,860,205),
       'r0': (350,225,560,285), 'r1': (650,225,860,285),
       'label': (35,225,300,285), 'chart_year': (345,650,560,710),
       'axis0': (30,600,135,650), 'axis100': (30,400,135,450)}
BASELINE, TOP, BAR_X = 625, 425, 460

def raster(value, previous, variant):
    im = Image.new('RGB', (920,740), 'white'); d=ImageDraw.Draw(im)
    font=ImageFont.truetype(FONT,32)
    def write(key, txt):
        x,y,_,_=BOX[key]; d.text((x+5,y+5),txt,font=font,fill='black')
    d.text((40,15),'KESTREL | Revenue statement',font=font,fill='black')
    write('unit', '' if variant=='missing_unit' else 'GBP thousands')
    swapped=variant=='swapped'; years=['2025','2024'] if swapped else ['2024','2025']
    vals=[value,previous] if swapped else [previous,value]
    for i in range(2):
        write(f'h{i}',years[i]);write(f'r{i}',str(vals[i]))
    write('label','Revenue');d.text((40,335),'Revenue chart',font=font,fill='black')
    write('axis0','0');write('axis100','100');write('chart_year','2025')
    d.line((145,TOP,145,BASELINE),fill='black',width=2)
    d.line((145,BASELINE,800,BASELINE),fill='black',width=2)
    chart=value+10 if variant=='conflict' else value
    d.rectangle((BAR_X-45,BASELINE-2*chart,BAR_X+45,BASELINE-1),fill=(20,90,180))
    if variant=='lowres': im=im.resize((460,370),Image.Resampling.LANCZOS).resize((920,740),Image.Resampling.BILINEAR)
    b=io.BytesIO();im.save(b,format='PNG');return b.getvalue()

def read_line(im, box):
    # Fixed template coordinates, not learned layout detection.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'crop.png';im.crop(box).save(p)
        result=subprocess.run(['tesseract',str(p),'stdout','-l','eng','--psm','7'],capture_output=True,text=True,timeout=10,check=True)
        return result.stdout.strip()

def parse_int(text):
    return int(text) if re.fullmatch(r'[0-9]{1,3}', text) else None

def chart_value(im, text):
    if (text['chart_year'],text['axis0'],text['axis100']) != ('2025','0','100'):
        return None
    ys=[y for y in range(TOP,BASELINE) if (lambda p:p[2]>p[0]+70 and p[2]>p[1]+45)(im.getpixel((BAR_X,y)))]
    if not ys or ys[-1]!=BASELINE-1 or len(ys)!=BASELINE-ys[0]: return None
    return Decimal(BASELINE-ys[0])/2

def read(blob):
    im=Image.open(io.BytesIO(blob)); im.load()
    if im.size!=(920,740): raise ValueError('unsupported template size')
    text={k:read_line(im,b) for k,b in BOX.items()}
    return text,chart_value(im,text),hashlib.sha256(blob).hexdigest()

def answer(text, chart, digest, mode):
    if mode not in {'naive','header','reconciled'}: raise ValueError('unknown mode')
    index=1
    if mode!='naive':
        if text['unit']!='GBP thousands' or text['label']!='Revenue': return {'status':'review','reason':'unit or row missing'}
        if sorted([text['h0'],text['h1']])!=['2024','2025']: return {'status':'review','reason':'ambiguous years'}
        index=0 if text['h0']=='2025' else 1
    n=parse_int(text[f'r{index}'])
    if n is None: return {'status':'review','reason':'unparseable cell'}
    if mode=='reconciled' and (chart is None or abs(Decimal(n)-chart)>Decimal('0.5')):
        return {'status':'review','reason':'chart absent or conflict'}
    evidence={'sha256':digest,'page':1,'cell_bbox':BOX[f'r{index}'],'header_bbox':BOX[f'h{index}'],'unit_bbox':BOX['unit'],'observed':text[f'r{index}']}
    if mode=='reconciled': evidence.update(chart_value=str(chart),chart_region=[145,TOP,800,BASELINE],chart_year_bbox=BOX['chart_year'],axis_bboxes=[BOX['axis0'],BOX['axis100']])
    return {'status':'draft','gbp':n*1000,'evidence':evidence}

def run():
    rng=random.Random(1105); records=[]; modes=['naive','header','reconciled']
    fixtures=ROOT/'fixtures'/'financial'; fixtures.mkdir(parents=True,exist_ok=True)
    for variant in ['clean','swapped','missing_unit','conflict','lowres']:
        for i in range(4):
            value=rng.randrange(40,81); prior=value-15
            blob=raster(value,prior,variant); file=f'{variant}_{i}.png';(fixtures/file).write_bytes(blob)
            text,chart,digest=read(blob); expected='review' if variant in {'missing_unit','conflict'} else 'draft'
            rec={'fixture':file,'variant':variant,'expected':expected,'gold_gbp':value*1000,'ocr':text,'chart':str(chart) if chart is not None else None,'sha256':digest,'answers':{m:answer(text,chart,digest,m) for m in modes}}
            records.append(rec)
    summary={}
    for m in modes:
        a=[(r,r['answers'][m]) for r in records]; drafts=[(r,x) for r,x in a if x['status']=='draft']
        good=sum((x['status']=='review' and r['expected']=='review') or (x['status']=='draft' and r['expected']=='draft' and x['gbp']==r['gold_gbp']) for r,x in a)
        bad=sum(r['expected']!='draft' or x['gbp']!=r['gold_gbp'] for r,x in drafts)
        summary[m]={'correct_disposition':good,'drafts':len(drafts),'unsafe_drafts':bad,'reviews':len(a)-len(drafts)}
    result={'experiment':'template-bounded actual OCR and raster chart decoding; synthetic documents','seed':1105,'python':platform.python_version(),'tesseract':subprocess.check_output(['tesseract','--version'],text=True).splitlines()[0],'cases':len(records),'summary':summary,'records':records}
    (ROOT/'outputs'/'financial_document_results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
if __name__=='__main__': run()
