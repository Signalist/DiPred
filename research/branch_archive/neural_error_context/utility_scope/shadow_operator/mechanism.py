"""Separate support fitting, chronological transfer and outer field dependence using source data."""
import argparse,pandas as pd,torch,numpy as np
from shadow_data import HERE,ROLES,get,device
from shadow_net import Shadow,lift
from train_shadow import NAMES


@torch.inference_mode()
def main(strong):
    folder=HERE/('strong' if strong else '.')
    if strong:
        from strong_anchor import load
    else:load=get
    ck=torch.load(folder/'adapt_42_900.pt',map_location='cpu');net=Shadow('adapt').cuda().eval();net.load_state_dict(ck['weights'])
    out=[];alpha=net.step.clone()
    for role in ROLES[2:]:
        d=load(role);arr=d['arrays'];meta=d['rows']
        for i in range(0,len(meta),5):
            sl=slice(i,i+5);x,b,f,g,h,y=[arr[k][sl].cuda() for k in NAMES]
            sup=[net.operator(x[:,:,:j],z) for j,z in [(8,f),(12,g)]];query=net.operator(x,h);targets=[x[:,:,8:],x[:,:,12:]]
            eff,_,_,_=net.fit_gate(sup,targets,query)
            old=torch.cat([net.predict_gate(z,z['prior'])-t for z,t in zip(sup,targets)],2);new=torch.cat([net.predict_gate(z,z['prior']+eff)-t for z,t in zip(sup,targets)],2)
            first=net.operator(x[:,:,:8],f[:,:,:4]);second=sup[1]
            early,_,_,_=net.fit_gate([first],[x[:,:,8:12]],second)
            before=net.predict_gate(second,second['prior']);after=net.predict_gate(second,second['prior']+early)
            p,_,adj,raw,_,_,_,_=net(x,b,f,g,h,True)
            # Disconnect only the latent update. The native path retains identical support statistics.
            net.step.zero_();zero=net(x,b,f,g,h);net.step.copy_(alpha)
            net.arm='mispair';wrong=net(x,b,f,g,h);net.arm='square';sq=net(x,b,f,g,h);net.arm='adapt'
            mask=net(x,h,f,g,h);rms=lambda v:v.square().flatten(1).mean(1)
            values=torch.stack([rms(old),rms(new),rms(before-targets[1]),rms(after-targets[1]),rms(raw-y),rms(adj-y),rms(p-y),rms(zero-y),rms(wrong-y),rms(sq-y),rms(mask-y),rms(eff),rms(adj-raw),((adj-raw)*(y-raw)).flatten(1).mean(1)],1).cpu().tolist()
            fields=['support_before','support_after','next_cut_before','next_cut_after','outer_history_before','outer_history_after','actual','no_step','wrong','square','native_mask','param2','state_energy','state_dot']
            for rec,a in zip(meta[sl],values):out.append(dict(role=role,**rec,**dict(zip(fields,a))))
    df=pd.DataFrame(out);df.to_csv(folder/'mechanism_windows.csv',index=False);df.groupby(['role','domain','file'])[fields].mean().groupby(level=[0,1]).mean().to_csv(folder/'mechanism_domains.csv')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--strong',action='store_true');a=ap.parse_args();device();main(a.strong)
