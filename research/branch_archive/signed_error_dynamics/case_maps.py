import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from records import records
from signed_model import ROOT,features,load_net
from fit_state import device

@torch.inference_mode()
def main():
    device()
    data=records('source_selection')
    j=min(range(len(data['rows'])),key=lambda i:(data['rows'][i]['file'],data['rows'][i]['origin']))
    px,b,v,y=[data[k][j:j+1].cuda() for k in ('pixel_features','native','direct','truth')]
    x=features(px,b,v,'moving_phase')
    yy,xx=np.unravel_index(x[0,0,:20,4:-4,4:-4].var(0).argmax().item(),(24,56))
    net,scale=load_net('moving_phase',42)
    d=net(x/scale)
    series=torch.stack([(y-v)[0,0],d[0,0],(y-v-d)[0,0]]).cpu().numpy()
    m=np.abs(series).max()
    fig,axs=plt.subplots(3,5,figsize=(12,4.5),layout='constrained')
    for k,label in enumerate(['Required','Predicted','Remaining']):
        for c,t in enumerate((4,8,12,16,20)):
            ax=axs[k,c]
            im=ax.imshow(series[k,t-1],cmap='viridis',vmin=-m,vmax=m,origin='lower',interpolation='nearest')
            ax.scatter(xx+4,yy+4,s=20,facecolor='none',edgecolor='white',linewidth=.7)
            ax.set_xticks([])
            ax.set_yticks([])
            if c==0: ax.set_ylabel(label)
            if k==0: ax.set_title(f'Lead {t}')
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8,label='Streamwise velocity correction')
    fig.savefig(ROOT/'case_maps.png',dpi=160)
    plt.close(fig)
if __name__=='__main__':
    main()
