from pathlib import Path
import argparse
from post_figure import Image, ImageDraw, font, INK, PAPER, PATH, WALL, RULE, SECONDARY, read
parser=argparse.ArgumentParser(description='Plot paired exact path accuracy by shortest-path length.')
parser.add_argument('root',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
root=args.root
rows=[r for seed in read(root/'run.json')['seeds'] for r in read(root/'test'/f'{seed}-tied'/'rows.json') if r['size']==17]
img=Image.new('RGB',(1440,790),PAPER); draw=ImageDraw.Draw(img)
def label(x,y,t,size=30,fill=INK,b=False):
 draw.text((x,y),t,anchor='lt',font=font(size,b),fill=fill)
draw.text((55,45),'Extra loops helped on the shorter paths',font=font(55,serif=True),fill=INK,anchor='lt')
label(55,130,'Exact shortest-path masks on 128 held-out 17×17 mazes, averaged over three seeds.',27,SECONDARY)
for x,c,l in [(55,WALL,'4 loops'),(240,PATH,'16 loops')]:
 draw.rectangle((x,204,x+25,229),fill=c); label(x+38,204,l,25)
for j,(lo,hi) in enumerate([(1,8),(9,16),(17,32),(33,10000)]):
 y=282+j*108; subset=[r for r in rows if lo<=r['distance']<=hi]; n=len({r['index'] for r in subset})
 label(55,y, ('33+ moves' if lo==33 else f'{lo}–{hi} moves'),30,b=True)
 label(55,y+40,f'{n} distinct boards',23,SECONDARY)
 for dy,depth,col in [(0,8,WALL),(42,32,PATH)]:
  group=[r for r in subset if r['blocks']==depth]; won=sum(r['exact'] for r in group); frac=won/len(group)
  draw.rectangle((342,y+dy+2,1160,y+dy+22),fill=RULE)
  if won:draw.rectangle((342,y+dy+2,342+818*frac,y+dy+22),fill=col)
  label(1194,y+dy,f'{100*frac:.1f}%  ({won}/{len(group)})',24)
label(55,735,'Path length counts grid moves along the unique route from the start to the exit.',24,SECONDARY)
img.save(args.output)
