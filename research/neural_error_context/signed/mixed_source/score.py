"""Score source-frozen methods. Only the five previously opened phases are eligible."""
import argparse,json
import pandas as pd,numpy as np
from io_mixed import HERE,TRANSFER,get,torch,device
from issue_mixed import restore_mixed
from fit_mixed import bundle,todev
from physical_metrics import rows as metrics
from score_signed import support_span
import importlib.util
from io_mixed import SIGNED
report_module=importlib.util.spec_from_file_location('signed_reporting',SIGNED/'summarize.py')
signed_reporting=importlib.util.module_from_spec(report_module);report_module.loader.exec_module(signed_reporting)
pair=signed_reporting.pair
@torch.inference_mode()
def main(stage):
    device();registry=stage+'_freeze.json';manifest=json.loads((HERE/registry).read_text());nets={tag:restore_mixed(tag,registry) for tag in manifest['models']};leads=[];align=[];line=pd.read_csv(TRANSFER/'field_file_lineage.csv').rename(columns={'split':'domain'})
    for phase in manifest['allowed_panels']:
        d=get(phase);arr=todev(d);meta=[dict(**a,phase=phase) for a in d['rows']]
        for i in range(0,len(meta),5):
            sl=slice(i,i+5);x,q,h,e,s,y=bundle(arr,sl);rows=meta[sl];fields={'H':h,'E':e,'S':s,'q':q}
            for t,net in nets.items():
                p,c,f,g,state=net(x,q,h,e,s,True);fields[t]=p
                # Project p-S onto (q-S,H-S,E-S); remove q too in the pure X ablation.
                qq=s if net.arm=='xonly' else q
                z=support_span(s,qq,torch.stack([h,e],2),p-s,y,p);av=lambda v:v.flatten(1).mean(1)
                zz=support_span(c,qq,torch.stack([h,e,s],2),f,y,p)
                more=torch.stack([av((c-y).square()),av(f.square()),av(f*(y-c)),av((p-y).square())]+[av(g[:,:,:,j]) for j in range(4)],1)
                for row,vals in zip(rows,torch.cat([z,more,zz[:,1:4]],1).cpu().tolist()):align.append(dict(**row,tag=t,**dict(zip(['total_energy','nonspan_energy','nonspan_alignment','projected_mse','clipped_mse','outside_hull_energy','outside_fraction','center_mse','field_energy','field_dot','mse','wq','wh','we','ws','free_nonspan_energy','free_nonspan_alignment','free_projected_mse'],vals))))
            for t,p in fields.items():leads.extend(metrics(rows,t,p,y,s))
        print('scored',phase,len(leads),flush=True)
    d=pd.DataFrame(leads).merge(line[['phase','domain','file','unique_content_in_sequence']],on=['phase','domain','file'],validate='many_to_one');d.to_csv(HERE/(stage+'_development_leads.csv.gz'),index=False);a=pd.DataFrame(align).merge(line[['phase','domain','file','unique_content_in_sequence']],on=['phase','domain','file'],validate='many_to_one');a.to_csv(HERE/(stage+'_alignment.csv.gz'),index=False)
    stats=[]
    for scope,filt in [('all',d),('unique',d[d.unique_content_in_sequence])]:
        filed=filt.groupby(['phase','domain','arm','file']).mean(numeric_only=True);filed.to_csv(HERE/(stage+'_'+scope+'_files.csv.gz'));g=filed.groupby(level=[0,1,2]).mean();g.to_csv(HERE/(stage+'_'+scope+'_scores.csv'))
        for (ph,dom),block in filed.reset_index().groupby(['phase','domain']):
            for met in ['mse','mean_field','dynamic','lag1','lag4']:
                piv=block.pivot(index='file',columns='arm',values=met)
                for candidate in ['mixed_signed_42_1500','original_signed_42_1500','mixed_generic_42_1500','mixed_xonly_42_1500','mixed_blend_42_1500']:
                    for name in list(piv):
                        if candidate in piv and name!=candidate:stats.append(dict(phase=ph,domain=dom,scope=scope,candidate_tag=candidate,reference=name,metric=met,**pair(piv[candidate],piv[name])))
    pd.DataFrame(stats).to_csv(HERE/(stage+'_file_pairs.csv'),index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',nargs='?',default='first');main(p.parse_args().stage)
