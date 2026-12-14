"""Draw the regular validation evidence directly from the audited summary."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT=Path(__file__).resolve().parent

def tracing(s):
    data=s['tracing']
    sites=data['sites']
    fig,axes=plt.subplots(1,6,figsize=(9,7),sharey=True,layout='constrained')
    vmax=max(abs(v['recovered']) for v in sites)
    norm=Normalize(-vmax,vmax)
    for i,(kind,pos) in enumerate((k,p) for k in ('residual','mlp','attention') for p in ('subject','last')):
        ax=axes[i]
        values=[v['recovered'] for v in sorted(sites,key=lambda e:e['layer']) if v['kind']==kind and v['position']==pos]
        im=ax.imshow(np.array(values)[:,None],cmap='RdBu',norm=norm,aspect='auto',interpolation='nearest')
        ax.set_title({'mlp':'MLP','residual':'Residual','attention':'Attention'}[kind]+'\n'+('subject' if pos=='subject' else 'last token'),fontsize=10)
        ax.set_xticks([])
        ax.set_yticks(range(16),range(1,17))
        if i==0:
            ax.set_ylabel('Regular Llama layer')
        if kind=='mlp' and pos=='subject':
            y=data['strongest']-1
            ax.add_patch(plt.Rectangle((-.48,y-.46),.96,.92,fill=False,lw=2,color='#df9f34'))
    fig.colorbar(im,ax=axes,label='Fraction of lost answer probability recovered',shrink=.65)
    fig.suptitle(f"Restoring one token at a time · {data['facts']} eligible facts",fontsize=15)
    fig.savefig(ROOT/'tracing.png',dpi=170)
    plt.close(fig)

def validation(s):
    totals=s['validation']
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,steps,title in zip(axes,[['efficacy'],['clean_specificity','specificity']],['Edited fact gives its new answer','Neighbor still gives its original answer']):
        vals=[100*totals[k]['mean'] for k in steps]
        for i,k in enumerate(steps):
            lo,hi=np.array(totals[k]['ci95'])*100
            ax.bar(i,vals[i],color='#347584' if k=='clean_specificity' else '#bc6243',width=.52)
            ax.errorbar(i,vals[i],yerr=[[vals[i]-lo],[hi-vals[i]]],fmt='none',color='black',capsize=3)
            ax.text(i,vals[i]*.52,f'{vals[i]:.1f}%',ha='center',color='white',weight='bold')
        ax.set_xlim(-.6,len(vals)-.4)
        ax.set_xticks(range(len(vals)),['After edit'] if len(vals)==1 else ['Clean','After edit'])
        ax.axhline(90 if len(vals)==1 else vals[0]-10,color='#4e5251',ls='--',lw=1)
        ax.set_ylim(0,106)
        ax.set_title(title,fontsize=10)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Percent of prompts')
    fig.suptitle('Regular Llama weight-edit validation',fontsize=14)
    fig.savefig(ROOT/'validation.png',dpi=170)
    plt.close(fig)
if __name__=='__main__':
    s=json.loads((ROOT/'summary.json').read_text())
    tracing(s)
    validation(s)
