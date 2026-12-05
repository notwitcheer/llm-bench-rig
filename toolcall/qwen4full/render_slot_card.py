import csv
import json
import os
from cardfit import FitCanvas
from PIL import ImageFont

# Post-media renderer. The scores come from the paired S5 result table, never literals.
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('Q4_CARD_OUT', os.path.join(BASE, 'slot-card.png'))
PHONE = os.environ.get('Q4_CARD_PHONE')
with open(os.path.join(BASE, 'run', 'paired', 'tc-s5-paired.csv'), newline='') as f:
    rows = list(csv.DictReader(f))
q4_s5 = sum(r['qwen4_outcome'] == 'correct' for r in rows)
q38_s5 = sum(r['q6_outcome'] == 'correct' for r in rows)
assert len(rows) == 100 and (q4_s5, q38_s5) == (65, 81)

BG='#182d3b'; PAPER='#f4ead5'; INK='#173142'; MUTED='#586a70'; RED='#b44932'; TEAL='#007c66'
c = FitCanvas(1600,1000,bg=BG,safe=38)
F='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FB='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FMB='/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
def font(path,size):return ImageFont.truetype(path,size)
def text(x,y,s,path,size,fill=INK,anchor='la',within=None):
    return c.text((x,y),s,font(path,size),fill,anchor,within=within)

paper=[55,55,1545,945]
c.box(paper,fill=PAPER,outline=INK,width=4,radius=22)
header=[90,88,1510,254]
c.box(header,fill=INK,radius=8)
text(120,108,'MODEL MIGRATION PASS',FB,59,PAPER,within=header)
text(122,184,'FULL-PASS REVIEW  /  RTX 5090',FMB,34,'#c7d5d8',within=header)
for y in range(290,870,27):c.draw.line([1180,y,1180,y+13],fill=MUTED,width=3)
c.draw.ellipse([1160,38,1200,72],fill=BG)
c.draw.ellipse([1160,928,1200,962],fill=BG)

passenger=[95,278,1140,398]
c.box(passenger,fill=PAPER)
text(112,286,'PASSENGER / CANDIDATE FILE',FMB,36,MUTED,within=passenger)
text(110,329,'QWEN4-35B-A3B',FB,52,INK,within=passenger)
journey=[95,416,1140,550]
c.box(journey,fill=PAPER)
text(112,426,'DEPARTURE',FMB,36,MUTED,within=journey)
text(112,474,'CANDIDATE',FB,58,INK,within=journey)
text(727,426,'DESTINATION',FMB,36,MUTED,within=journey)
text(727,474,'DAILY SLOT',FB,58,INK,within=journey)
c.draw.line([590,495,650,495],fill=TEAL,width=14)
c.draw.polygon([(650,467),(700,495),(650,523)],fill=TEAL)

scorebox=[95,572,655,778]
c.box(scorebox,fill=PAPER)
text(112,580,'MULTI-TURN SCORE',FMB,36,MUTED,within=scorebox)
text(110,625,f'{q4_s5} / 100',FB,96,RED,within=scorebox)
text(112,735,f'QWEN3.8: {q38_s5} / 100',FMB,36,INK,within=scorebox)
stamp=[735,585,1120,755]
c.box(stamp,fill=PAPER,outline=RED,width=8,radius=3)
c.box([749,599,1106,741],outline=RED,width=3,radius=2)
text(760,620,'NO SWAP',FB,64,RED,within=stamp)
text(805,685,'KEEP CURRENT',FMB,34,RED,within=stamp)

fields=[95,783,1140,878]
c.box(fields,fill=PAPER)
for i,(lab,val) in enumerate((('TEST GATE','S5'),('CHECKS RUN','9 LEGS'),('REVIEW DATE','05 DEC 2026'))):
    x=112+i*350
    text(x,785,lab,FMB,36,MUTED,within=fields)
    text(x,827,val,FB,36,INK,within=fields)

stub=[1200,278,1505,889]
c.box(stub,fill=PAPER)
text(1225,290,'SLOT STATUS',FMB,36,MUTED,within=stub)
text(1225,354,'NOT',FB,72,RED,within=stub)
text(1225,438,'ISSUED',FB,64,RED,within=stub)
text(1225,545,'S5 SCORES',FMB,34,MUTED,within=stub)
text(1225,598,f'QWEN4  {q4_s5}',FB,40,INK,within=stub)
text(1225,658,f'QWEN3.8  {q38_s5}',FB,34,INK,within=stub)
x=1225
for w in (5,2,8,3,3,6,2,9,4,2,5,7,2,4,8,3,6,2,7,4):
    c.draw.rectangle([x,793,x+w,851],fill=INK)
    x+=w+5

footer=[95,892,1140,940]
c.box(footer,fill=PAPER)
text(112,899,'OTHER CHECKS STAYED CLOSE. THE SLOT STAYS WITH QWEN3.8.',FMB,30,INK,within=footer)
if PHONE:
    c.save(OUT,phone=PHONE)
else:
    c.save(OUT)
print(json.dumps({'multi_turn':[q4_s5,q38_s5],'legs':9,'card':OUT,'phone':PHONE},indent=2))
