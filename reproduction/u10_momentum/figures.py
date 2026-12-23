"""Categorical endpoint comparisons and fixed-window weights, using only saved scalar metrics."""
from train import ROOT,read
from xml.sax.saxutils import escape
from xml.etree import ElementTree as ET
def figure():
    data=read(ROOT/'verified.json')
    rows=data['results']
    keys=['b60','b70','b80','b90','b94','b95','b96','b97','b98','b99','search/trial01']
    ink,muted,line,green,red,blue='#162D43','#52677B','#DFE6EE','#007F6C','#AA482B','#265DB3'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="837" viewBox="0 0 1120 837" role="img"><title>Muon momentum and validation NLL for individual trajectories</title><rect width="1120" height="837" fill="white"/>','<g font-family="Arial,DejaVu Sans,sans-serif">']
    def text(x,y,s,z=15,c=ink,anchor='start',bold=False):
        wt='700' if bold else '400'
        parts.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{z}" font-weight="{wt}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def rule(x,y,a,b,c=line,w=1,dash=''):
        parts.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    def rect(x,y,w,h,c):
        parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h}" fill="{c}"/>')
    text(42,40,'FINEWEB   /   10M TOKENS     +     D9     +     SEED 0',14,blue,bold=True)
    text(42,80,'Higher terminal momentum improved the ensemble up to 0.99',28,bold=True)
    text(42,108,'Independent fits on 226 snapshots. Each run starts at 0.95 and shares the first 97 epochs. Lower NLL is better.',16,muted)
    Y=lambda v:145+(4.36-v)*3440
    for v in [4.36,4.34,4.32,4.30,4.28]:
        rule(98,Y(v),1080,Y(v))
        text(82,Y(v)+5,f'{v:.2f}',14,muted,'end')
    zero=Y(rows['b95']['val'])
    rule(98,zero,1080,zero,blue,1.4,'4 5')
    text(1077,zero-9,'Fixed 0.95',14,blue,'end',True)
    for j,k in enumerate(keys):
        a=rows[k]
        x=142+89*j
        y=Y(a['val'])
        color=red if j<5 else blue if j==5 else green
        rule(x,y,x,zero,color,3)
        parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"><title>{a["val"]:.6f} nats/token</title></circle>')
        text(x,y-13 if j<=5 else y+24,f'{a["val"]:.4f}',14,color,'middle',True)
        text(x,450,f'{a["beta_end"]:.3f}'.rstrip('0'),15,ink,'middle',True)
    text(585,478,'Terminal momentum (discrete settings)',15,muted,'middle')
    rule(42,500,1080,500)
    text(42,541,'Where the ensemble puts its weight',24,bold=True)
    colors=['#D2DEE9','#90B1D1','#386DA6','#153C6B']
    for i,(x,lab) in enumerate(zip([155,353,550,753],['Epochs 1–97','98–140','141–183','184–226'])):
        rect(x,563,14,14,colors[i]);text(x+21,576,lab,14,muted)
    text(1023,576,'ESS',14,muted,'middle',True)
    for j,k in enumerate(['b70','b80','b90','b95','b99']):
        a=rows[k]
        x=155
        y=595+38*j
        text(126,y+19,f'{a["beta_end"]:.2f}',16,ink,'end',True)
        for h,c in zip(['pre','early','middle','late'],colors):
            w=a[h]*804
            rect(x,y,w,28,c)
            text(x+w/2,y+19,f'{a[h]:.1%}',13,ink if h in ['pre','early'] else 'white','middle',True)
            x+=w
        assert abs(x-959)<1e-6
        text(1023,y+20,f'{a["ess"]:.1f}',16,ink,'middle',True)
    text(42,815,'ESS = 1 / sum of squared snapshot weights. Each row uses one trajectory. All panels use A = 0.85 and y = 0.40.',14,muted)
    parts.append('</g></svg>')
    xml=''.join(parts)
    ET.fromstring(xml)
    (ROOT/'momentum.svg').write_text(xml)
if __name__=='__main__':figure()
