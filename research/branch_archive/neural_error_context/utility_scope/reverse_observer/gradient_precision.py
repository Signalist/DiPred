"""Float64 central difference of both legal backcast VJPs on a genuine source window."""
import json
import torch
from audit_reverse import value
from issued import HERE,bundle
from reverse_net import discrepancy
from train_repair import load_reverse
from fit_state import device

def main():
    device()
    torch.manual_seed(44)
    xs,zs,_=bundle('source_selection')['data']
    x=xs[:1].cuda().double();p=zs[:1,:,5].cuda().double()
    net=load_reverse('expanded').double()
    a,l,_=discrepancy(net,x,p,'signed')
    rows=[]
    for label,g in [('anchor',a),('self',l)]:
        d=torch.randn_like(p)*.25+g/g.square().mean().sqrt()
        exact=-torch.stack([(op*d).sum() for op in (a,l)])
        for step in [1e-6,3e-7,1e-7,3e-8]:
            with torch.no_grad():
                num=(value(x,p+step*d,net)-value(x,p-step*d,net))/(2*step)
            relative=(num-exact).abs()/torch.maximum(num.abs(),exact.abs()).clamp_min(1e-10)
            rows.append(dict(direction=label,step=step,relative=relative.tolist()))
    assert max(max(r['relative']) for r in rows if r['step']==3e-8)<1e-5
    (HERE/'gradient_precision.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
if __name__=='__main__':main()
