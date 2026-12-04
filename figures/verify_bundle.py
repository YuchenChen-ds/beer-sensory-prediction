"""Verify source digests, per-figure files and PNG metadata; not a visual audit."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageOps,ImageDraw,ImageFont
from catalog import FIGURES
ROOT=Path(__file__).resolve().parent

def verify():
    from plot_common import source
    inputs=json.loads((ROOT/'data_sources.json').read_text(encoding='utf-8'))['inputs'];checks=[]
    for r in inputs:
        p=source(r['logical']);actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=r['sha256']:raise ValueError('Source digest mismatch: '+r['logical'])
    for stem,module,func,title,problem in FIGURES:
        for ext in ['.py','.png','.svg']:
            if not (ROOT/(stem+ext)).is_file():raise FileNotFoundError(stem+ext)
        with Image.open(ROOT/(stem+'.png')) as im:
            im.load();dpi=im.info.get('dpi',(0,0));w,h=im.size
            if min(dpi)<299:raise ValueError('PNG dpi too low: '+stem)
            checks.append({'stem':stem,'title':title,'pixels':[w,h],'dpi':list(dpi),'mode':im.mode,'bytes':(ROOT/(stem+'.png')).stat().st_size})
    (ROOT/'文件检查.json').write_text(json.dumps({'source_files_verified':len(inputs),'figures_verified':len(checks),'figures':checks},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'VERIFIED {len(inputs)} input hashes; {len(checks)} PNG/SVG/Python sets',flush=True)

def contacts():
    try:font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    except OSError:font=ImageFont.load_default()
    for batch,start in enumerate(range(0,len(FIGURES),6),1):
        subset=FIGURES[start:start+6];sheet=Image.new('RGB',(1560,3*530),'#EDF2F4');draw=ImageDraw.Draw(sheet)
        for j,(stem,_,_,title,_) in enumerate(subset):
            with Image.open(ROOT/(stem+'.png')) as im:thumb=ImageOps.contain(im.convert('RGB'),(750,474))
            x=(j%2)*780+(780-thumb.width)//2;y=(j//2)*530+34
            sheet.paste(thumb,(x,y));draw.text(((j%2)*780+15,(j//2)*530+6),f'{start+j+1:02d} {title}',font=font,fill='#243647')
        sheet.save(ROOT/f'总览_{batch}.jpg',quality=92)

if __name__=='__main__': verify()
