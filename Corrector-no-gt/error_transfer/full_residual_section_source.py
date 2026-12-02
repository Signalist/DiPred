"""Can an earlier, localized section of measured error explain downstream parent errors relevant to the next window?"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT
from .full_residual_material_origin import JOBS, coverage, support_at
from .full_residual_momentum import DT_OVER_DX
from .full_residual_smoother import Bank, MIDDLE, Propagator, coeff, middle
from wake_audit.evaluate import configure


LAGS=(0,3,6)
OFFSETS=(-1,0,1)


def crossings(path,j,cover,gate):
    b=path.size(0)
    ticks=torch.arange(20*j+10,20*j+20,device=path.device)
    yy,xx=torch.meshgrid(torch.arange(16,device=path.device),torch.arange(32,device=path.device),indexing="ij")
    pos=torch.stack((xx,yy),-1).to(path.dtype)[None,None].expand(b,10,-1,-1,-1).clone()
    norm=path.new_tensor([2/31,2/15])
    factor=path.new_tensor([DT_OVER_DX/2,-DT_OVER_DX/2])
    gate=gate[:,None,None,None]
    live=(pos[...,0]>=gate)&(pos[...,0]>=MIDDLE.start)&(pos[...,0]<MIDDLE.stop)&(support_at(cover,pos,norm)>.99)
    time=torch.zeros_like(pos[...,0])
    row_at=torch.zeros_like(time)
    def vel(v,at):
        return F.grid_sample(v,(at*norm-1).reshape(b,160,32,2),align_corners=True,padding_mode="border").unflatten(2,(10,16)).permute(0,2,3,4,1)*factor
    for t in range(int(ticks.max()),7,-1):
        active=live&(ticks>=t)[None,:,None,None]
        mid=pos-.5*vel(path[:,:,t],pos)
        old=pos-vel((path[:,:,t]+path[:,:,t-1])*.5,mid)
        inside=(old[...,1]>=0)&(old[...,1]<=15)&(support_at(cover,mid,norm)>=.99)&(support_at(cover,old,norm)>=.99)
        cross=active&inside&(old[...,0]<gate)
        frac=((pos[...,0]-gate)/(pos[...,0]-old[...,0]).clamp_min(1e-12)).clamp(0,1)
        time=torch.where(cross,t-frac,time)
        row_at=torch.where(cross,pos[...,1]+frac*(old[...,1]-pos[...,1]),row_at)
        live=live&~(active&(~inside|cross))
        pos=torch.where((active&live)[...,None],old,pos)
    # Every observed frame needed for any oracle or control precedes the entire ten-frame target.
    valid=(time>=7)&(time.ceil()<ticks.min())&(row_at>=1)&(row_at<=14)
    return row_at,time,valid


def section(field,gate,y,t,mask,offset,lag):
    n=len(field)
    ii=torch.arange(n,device=field.device)[:,None,None,None]
    yy=(y+offset).clamp(0,15)
    tt=(t-lag).clamp(0,field.size(2)-1)
    yi=yy.long()
    ti=tt.long()
    z=field.permute(0,2,3,4,1)
    gx=gate[:,None,None,None]
    def time_interp(row):
        return torch.lerp(z[ii,ti,row,gx],z[ii,(ti+1).clamp_max(field.size(2)-1),row,gx],(tt-ti)[...,None])
    values=torch.lerp(time_interp(yi),time_interp((yi+1).clamp_max(15)),(yy-yi)[...,None])
    return values.permute(0,4,1,2,3)*mask[:,None]


def verify_timestamps():
    path=torch.zeros(1,2,60,16,32,device="cuda")
    path[:,0]=2/DT_OVER_DX
    gate=torch.tensor([11],device="cuda")
    cover=torch.ones(1,1,16,32,device="cuda")
    row,time,valid=crossings(path,1,cover,gate)
    assert valid[0,0,8,20] and abs(float(time[0,0,8,20])-21)<1e-4
    assert not valid[0,-1,8,20] and (time[valid].ceil()<30).all()
    stamp=torch.arange(60,device="cuda")[None,None,:,None,None]+torch.arange(16,device="cuda")[None,None,None,:,None]*2
    stamp=stamp.expand_as(path).float()
    value=section(stamp[:,:,:30],gate,row,time,valid,1,3)
    assert abs(float(value[0,0,0,8,20])-36)<1e-4
    changed=stamp.clone()
    changed[:,:,30:]+=100
    torch.testing.assert_close(section(changed,gate,row,time,valid,1,3),value,atol=0,rtol=0)


def score(bank,source,prop):
    rows=[]
    for seed in (42,7):
        for role,table in (("fit",bank.fit),("held",bank.held)):
            tr=table[table.origin_seed==seed]
            for chunk in np.array_split(tr.index,len(tr)//4):
                assert bank.rows.loc[chunk].file.nunique()==1
                info=bank.rows.loc[chunk]
                idx=torch.tensor(chunk.values,device="cuda")
                other=[]
                for r in info.itertuples():
                    same=bank.rows[bank.rows.file==r.file]
                    alt=(same.origin-r.origin).abs()
                    assert alt.max()>=100
                    other.append(alt.idxmax())
                alt=torch.tensor(other,device="cuda")
                cover=coverage(source,info)
                # First coarse column strictly to the right of every coarse cell touching an initial all-zero pixel.
                columns=torch.arange(32,device="cuda")[None,:]
                last=torch.where((cover[:,0]<1).any(1),columns,torch.full_like(columns,-1)).amax(1)
                gate=(last+1).long()
                assert ((gate>=1)&(gate<MIDDLE.stop)).all()
                get=lambda v,ids:v[ids].transpose(1,2).flatten(2,3)
                issued=get(bank.issued,idx)
                raw=get(bank.raw,idx)
                error=get(bank.truth,idx)-issued
                wrong=get(bank.truth,alt)-get(bank.issued,alt)
                for j in JOBS:
                    jj=torch.full_like(idx,j)
                    yy,tt,mask=crossings(issued,j,cover,gate)
                    parent=(bank.truth[idx,j]-bank.issued[idx,j])[:,:,10:]
                    parent=middle(parent-parent.mean(2,keepdim=True))
                    truth,y=bank.labels(idx,jj)
                    for name,f in (("measured_section",error),("other_origin",wrong),("issued_gap",issued-raw),
                                   ("issued_velocity",issued)):
                        available=f[:,:,:20*j+10]
                        qs=[coeff(section(available,gate,yy,tt,mask,dy,lag),10) for dy in OFFSETS for lag in LAGS]
                        # Both velocity components at the section can influence either target component.
                        qs.extend([z.flip(1) for z in tuple(qs)])
                        if name=="measured_section":
                            oracle=coeff(parent*mask[:,None],10)
                        for level in ("parent","child"):
                            fields=qs if level=="parent" else [prop.apply(q,jj) for q in qs]
                            ref=truth if level=="parent" else y
                            local=oracle if level=="parent" else prop.apply(oracle,jj)
                            z=torch.stack([*fields,local,ref],1).flatten(2).double()
                            divisor=(10 if level=="parent" else 20)*2*16*32
                            gram=z@z.transpose(1,2)/divisor
                            denom=truth.double().square().sum(2).mean((1,2,3))/10 if level=="parent" else bank.mse[idx,j]
                            prior=mask.sum((1,2,3)).clamp_min(1)
                            stats=torch.stack((denom,mask[...,MIDDLE].double().mean((1,2,3)),
                                (mask*(tt>=20)).double().sum((1,2,3))/prior,
                                (parent.double().square()*mask[:,None]).sum((1,2,3,4))/parent.double().square().sum((1,2,3,4)).clamp_min(1e-30)),1)
                            for i,m,data,g,a in zip(chunk,gram.cpu().numpy(),stats.tolist(),gate.tolist(),other):
                                rec=dict(**bank.rows.iloc[i].to_dict(),other_origin=bank.rows.iloc[a].origin,role=role,gate=g,
                                         window=j+1,arm=name,level=level,**dict(zip(("mse","coverage","after_init","energy"),data)))
                                rec.update({f"g{u}_{v}":m[u,v] for u in range(len(m)) for v in range(u,len(m))})
                                rows.append(rec)
        print("completed",seed,flush=True)
    return pd.DataFrame(rows)


def summarize(d):
    n=2*len(LAGS)*len(OFFSETS)+2
    frames=[]
    weights={}
    for key,part in d.groupby(["origin_seed","window","level","arm"]):
        g=np.empty((len(part),n,n))
        for u in range(n):
            for v in range(u,n):
                g[:,u,v]=g[:,v,u]=part[f"g{u}_{v}"]
        train=part[part.role=="fit"]
        weight=1/(train.groupby("file").file.transform("size")*train.groupby("condition").file.transform("nunique"))
        moment=np.average(g[part.role=="fit"],axis=0,weights=weight)
        xx=moment[:-2,:-2]
        diag=xx.diagonal()
        w=np.linalg.solve(xx+(.04*diag+.00004*diag.mean()+1e-20)*np.eye(len(diag)),moment[:-2,-1])
        weights[key]=w
        gain=2*g[:,:-2,-1]@w-np.einsum("i,nij,j->n",w,g[:,:-2,:-2],w)
        frames.append(part.iloc[:,:part.columns.get_loc("g0_0")].assign(gain=gain,oracle=2*g[:,-2,-1]-g[:,-2,-2]))
    torch.save(weights,ROOT/"weights/full_residual_section_source.pt")
    s=pd.concat(frames)
    by=["origin_seed","window","level","arm","role"]
    vals=["mse","gain","oracle","energy","coverage","after_init"]
    re=s.groupby(by+["condition","file"])[vals].mean().groupby(by+["condition"]).mean()
    eq=re.groupby(by).mean().assign(condition="equal_Re").set_index("condition",append=True)
    tab=pd.concat((re,eq)).reset_index()
    tab["gain_pct"]=100*tab.gain/tab.mse
    tab["oracle_pct"]=100*tab.oracle/tab.mse
    return tab


@torch.inference_mode()
def main():
    verify_timestamps()
    data=Episodes("dipred","fit")
    bank=Bank()
    op=Propagator.__new__(Propagator)
    op.filters=torch.load(ROOT/"weights/full_residual_smoother_operator.pt",map_location="cuda")
    d=score(bank,data,op)
    p=ROOT/"results"
    d.to_csv(p/"full_residual_section_source_records.csv.gz",index=False)
    s=summarize(d)
    s.to_csv(p/"full_residual_section_source_summary.csv",index=False)
    print(s.query('role=="held" and condition=="equal_Re" and level=="child"')[
        ["origin_seed","window","arm","gain_pct","oracle_pct","coverage","energy","after_init"]].round(3).to_string(index=False))


if __name__=="__main__":
    configure("cuda")
    main()
