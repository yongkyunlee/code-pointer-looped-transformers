"""Plot the audited counts and literal eight-token generations with Pillow."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

from PIL import Image, ImageDraw

from design import RULES, BUDGETS, PASSES

HERE = Path(__file__).resolve().parent
# Reuse the original 00zv font fallback, including glyphs generated outside English.
spec = importlib.util.spec_from_file_location('sibling_figure_fonts', HERE.parent/'sibling-completions'/'figures.py')
fonts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fonts)
PAPER, INK, MUTED, GRID = '#fcfbf8', '#172d34', '#485a62', '#d4dddf'
W = 1800
COLORS = {'middle6':'#a64e0b', 'last2':'#14745f', 'last6':'#916a05',
          'middle1':'#b44772', 'middle2':'#5f52a2', 'llama4':'#163d69'}
LABELS = {'middle6':'Middle six', 'last2':'Last two', 'last6':'Last six',
          'middle1':'Single middle', 'middle2':'Middle two', 'llama4':'Recurrent Llama'}
ORDER = tuple(RULES)


def text(draw,x,y,s,size=26,style='regular',color=INK,anchor='lt'):
    draw.text((x,y),str(s),font=fonts.font(size,style),fill=color,anchor=anchor)


def page(height,title,sub):
    img=Image.new('RGB',(W,height),PAPER)
    draw=ImageDraw.Draw(img)
    heading_size = 54
    while fonts.font(heading_size, 'bold').getlength(title) > W-104:
        heading_size -= 1
    text(draw,52,40,title,heading_size,'bold')
    subtitle_size = 28
    while fonts.font(subtitle_size).getlength(sub) > W-108:
        subtitle_size -= 1
    text(draw,54,118,sub,subtitle_size,color=MUTED)
    return img,draw


def mark(draw,k,x,y,r=7):
    c=COLORS[k]
    if k=='llama4':
        draw.ellipse((x-r-2,y-r-2,x+r+2,y+r+2),fill=c,outline=PAPER,width=2)
    elif k in ('last2','middle2'):
        draw.polygon([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],fill=c)
    elif k in ('middle6','last6'):
        draw.rectangle((x-r,y-r,x+r,y+r),fill=PAPER,outline=c,width=3)
    else:
        draw.polygon([(x,y-r-1),(x+r+1,y+r),(x-r-1,y+r)],fill=c)


def legend(draw,top):
    for j,key in enumerate(ORDER):
        x=58+(j%3)*568
        y=top+47*(j//3)
        draw.line((x,y+13,x+53,y+13),fill=COLORS[key],width=6 if key=='llama4' else 4)
        mark(draw,key,x+26,y+13)
        text(draw,x+69,y,LABELS[key],27,'bold' if key=='llama4' else 'regular')


def curves(draw,estimates,by):
    legend(draw,190)
    for i,(panel,title,n) in enumerate([('ranked','Correct top-ranked digit',320),('written','Correct written answer',80)]):
        origin=63+889*i
        x0,x1=origin+56,origin+775
        y0,y1=377,715
        text(draw,origin,304,f'{title}  ·  {n} prompts',32,'bold')
        for val in range(0,n+1,n//4):
            y=y1-(y1-y0)*val/n
            draw.line((x0,y,x1,y),fill=GRID,width=2)
            text(draw,x0-13,y,val,23,color=MUTED,anchor='rm')
        if panel == 'ranked':
            chance = n/10
            y = y1-(y1-y0)*chance/n
            for x in range(x0, x1, 14):
                draw.line((x,y,min(x+5,x1),y),fill='#79878b',width=2)
            text(draw,origin,348,'Dotted line marks the 32 correct answers expected by chance.',21,color=MUTED)
        grid=BUDGETS if by=='added_calls' else PASSES
        for j,v in enumerate(grid):
            x=x0+j*(x1-x0)/(len(grid)-1)
            text(draw,x,y1+16,str(v),23,anchor='mt')
        for k in ORDER:
            chosen=[r for r in estimates if r['rule']==k and r['panel']==panel and r['group']=='all'
                    and int(r[by]) in grid]
            chosen.sort(key=lambda r:int(r[by]))
            if [int(r[by]) for r in chosen]!=list(grid):
                raise ValueError(f'Grid incomplete for {panel}, {k}, {by}')
            points=[(x0+j*(x1-x0)/(len(grid)-1),y1-(y1-y0)*int(r['correct'])/n) for j,r in enumerate(chosen)]
            draw.line(points,fill=COLORS[k],width=6 if k=='llama4' else 4)
            for x,y in points:
                mark(draw,k,x,y,6)
        label='Added layer calls per forward' if by=='added_calls' else 'Passes through the chosen layers'
        text(draw,(x0+x1)/2,773,label,26,'bold',anchor='mt')


def glyph_lines(value,width):
    # Preserve whole generations and make line breaks visible. Escape unsupported characters.
    value=value.replace('\r',r'\r').replace('\n',r'\n').replace('\t',r'\t')
    if not value:
        value='(empty)'
    result,line,used=[],[],0
    for i, char in enumerate(value):
        if char == ' ' and ((i > 0 and value[i-1] == ' ') or (i+1 < len(value) and value[i+1] == ' ')):
            char = '·'
        chunk,f=fonts.glyph(char)
        if used+f.getlength(chunk)>width and line:
            result.append(line)
            line,used=[],0
        line.append((chunk,f))
        used+=f.getlength(chunk)
    return result+[line]


def panel(estimates,summary,out):
    cells={(r['rule'],r['depth']):r for r in summary['france']}
    rows=[]
    for k in ORDER:
        lines=[glyph_lines(cells[k,d]['completion'],608) for d in (8,128)]
        rows.append((k,lines,max(61,17+max(map(len,lines))*32)))
    height=1118+sum(h for _,_,h in rows)
    written = {(r['rule'], int(r['added_calls'])): r for r in estimates
               if r['panel'] == 'written' and r['group'] == 'all'}
    regular = [key for key in RULES if key != 'llama4']
    deepest = max(BUDGETS)
    baseline = written[regular[0], 0]
    reference = written['llama4', deepest]
    endpoints = {int(written[rule, deepest]['correct']) for rule in regular}
    if len(regular) == 5 and endpoints == {0}:
        title = 'All five regular Llama rules lost every correct written answer'
        subtitle = (f"Regular Llama scored {baseline['correct']}/{baseline['n']} at one pass and "
                    f"0/{baseline['n']} after {deepest} extra layer calls. "
                    f"The recurrent sibling scored {reference['correct']}/{reference['n']} at +{deepest}.")
    else:
        title = 'Correct answers when Llama repeats different layers'
        subtitle = 'Five rules repeat layers of the same regular Llama. The recurrent sibling was trained to repeat its six-layer core.'
    im,draw=page(height,title,subtitle)
    curves(draw,estimates,'added_calls')
    draw.line((55,848,W-55,848),fill=GRID,width=2)
    text(draw,55,875,'“The capital of France is”',38,'bold')
    text(draw,55,940,'Layer choice',25,'bold',color=MUTED)
    text(draw,400,940,'8 passes  ·  7 to 42 added calls',25,'bold',color=MUTED)
    text(draw,1083,940,'128 passes  ·  127 to 762 added calls',25,'bold',color=MUTED)
    y=989
    for k,columns,h in rows:
        draw.line((55,y-9,W-55,y-9),fill=GRID,width=1)
        mark(draw,k,68,y+17)
        text(draw,91,y+4,LABELS[k],27,'bold',COLORS[k])
        for start,units in zip((400,1083),columns):
            for j,line in enumerate(units):
                x=start
                for char,f in line:
                    draw.text((x,y+28+32*j),char,font=f,fill=INK,anchor='ls')
                    x+=f.getlength(char)
        y+=h
    text(draw,55,y+8,'Vertical axes count correct answers. Horizontal spacing doubles the equivalent six-layer pass count at each tick.',25,color=MUTED)
    text(draw,55,y+50,'The text compares equal passes through one, two or six layers. Up to eight greedy tokens are shown. Dots mark repeated spaces.',23,color=MUTED)
    im.save(out/'layer-choice.png')


def passes(estimates,out):
    im,draw=page(928,'Correct answers by number of passes',
                 'At 128 passes the single layer costs 127 extra layer calls. The two-layer rules cost 254, and the six-layer rules cost 762.')
    curves(draw,estimates,'depth')
    text(draw,55,854,'Correct prompts on the vertical axes. Pass counts double at each tick.',25,color=MUTED)
    im.save(out/'by-passes.png')


def tasks(estimates,out):
    im,draw=page(1097,'Correct answers by question type',
                 'Scores after 762 added layer calls. The number beside each rule gives its correct count at one pass on the whole panel.')
    panels=[('ranked','Highest-ranked digit',80),('written','Correct written answer',20)]
    xval=[379,482,585,688]
    for j,(panel,title,n_task) in enumerate(panels):
        x=56+j*888
        text(draw,x,205,title,34,'bold')
        text(draw,x,269,'Rule',24,'bold',color=MUTED)
        text(draw,x+278,269,'Start',24,'bold',color=MUTED,anchor='mt')
        for col,task in enumerate(('Math','Lookup','Sort','Index')):
            text(draw,x+xval[col],269,task,23,'bold',color=MUTED,anchor='mt')
        for i,k in enumerate(ORDER):
            y=352+i*87
            draw.line((x,y-18,x+774,y-18),fill=GRID,width=1)
            text(draw,x,y,LABELS[k],26,'bold',COLORS[k])
            selected=[r for r in estimates if r['panel']==panel and r['rule']==k and int(r['added_calls'])==762]
            overall=next(r for r in selected if r['group']=='all')
            text(draw,x+278,y,f"{overall['native_correct']}/{overall['n']}",23,anchor='mt')
            for col,task in enumerate(('arithmetic','lookup','sorting','indexing')):
                r=next(r for r in selected if r['group']=='category' and r['value']==task)
                k_ok=int(r['correct'])
                frac=k_ok/n_task
                cx=x+xval[col]
                rgb=tuple(round(a+(b-a)*frac) for a,b in zip((239,243,243),(28,93,89)))
                draw.rounded_rectangle((cx-40,y-9,cx+40,y+39),radius=6,fill=rgb)
                text(draw,cx,y,k_ok,25,'bold',color='white' if frac>.55 else INK,anchor='mt')
        text(draw,x,904,f'Each task contains {n_task} prompts. Darker cells contain more correct answers.',22,color=MUTED)
    text(draw,56,1009,'Math asks for the last digit of a sum or difference. Lookup uses named keys. Sort asks for a ranked digit. Index uses positions in an unsorted list.',23,color=MUTED)
    im.save(out/'by-task.png')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path,nargs='?',default=HERE)
    args=ap.parse_args()
    with (args.directory/'estimates.csv').open() as f:
        estimates=list(csv.DictReader(f))
    summary=json.loads((args.directory/'summary.json').read_text())
    panel(estimates,summary,args.directory)
    passes(estimates,args.directory)
    tasks(estimates,args.directory)


if __name__=='__main__':
    main()
