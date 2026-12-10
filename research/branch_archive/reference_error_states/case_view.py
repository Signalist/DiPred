import pandas as pd
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,load,threshold,states
from train_error import restored
from fit_state import device

@torch.inference_mode()
def main():
    device()
    raw=load('source_selection')
    j=min(range(len(raw['rows'])),key=lambda i:(raw['rows'][i]['file'],raw['rows'][i]['origin']))
    z=raw['z'][j:j+1].cuda()
    var=z[0,2:22,4:-4,4:-4].var(0)
    yy,xx=np.unravel_index(var.argmax().item(),var.shape)
    yy,xx=yy+4,xx+4
    data=raw['rows'][j]
    e=raw['e'][j,0,:,yy,xx].numpy()
    net=restored('mix_cond',42)
    tau=threshold()
    d,l,a=net(z,tau)
    p=l.softmax(3)
    probs=p[0,0,:,:,yy,xx].cpu().numpy()
    out=d[0,0,:,yy,xx].cpu().numpy()
    delta=tau[0,0,0,0,0].item()
    leads=np.arange(1,21)
    table=pd.DataFrame(dict(**data,y=yy,x=xx,lead=leads,required=e,predicted=out,p_negative=probs[:,0],
                     p_near=probs[:,1],p_positive=probs[:,2],threshold=delta))
    table.to_csv(ROOT/'case.csv',index=False)
    fig,axs=plt.subplots(2,1,figsize=(9,5),sharex=True)
    axs[0].axhspan(-delta,delta,color='0.91',label='Near-reference band')
    axs[0].plot(leads,e,'.-',label='Measured minus strong direct')
    axs[0].plot(leads,out,'.-',label='Legal predicted correction')
    axs[0].set(ylabel='Velocity correction',title=f"{data['file']} · origin {data['origin']} · u at (y={yy}, x={xx})")
    axs[0].legend(fontsize=8,ncol=3)
    for k,name in enumerate(['Below','Near','Above']):
        axs[1].plot(leads,probs[:,k],'.-',label=name)
    axs[1].set(xlabel='Forecast lead',ylabel='Predicted probability',xlim=(1,20),ylim=(0,1),xticks=[1,4,8,12,16,20])
    axs[1].legend(ncol=3)
    fig.tight_layout()
    fig.savefig(ROOT/'case.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':
    main()
