"""Generate the parameter sweep and the response to a load reversal."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from analysis import read,vector,green,sequence,root

def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#d4dee3',linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    ax.spines[['left','bottom']].set_color('#81939e')

def curves():
    records=read('counts.csv')
    n=[90,130]
    target=green(vector(records,'ref')[n])
    mix=green((vector(records,'p10')[n]+vector(records,'p25')[n])/2)
    fig,ax=plt.subplots(figsize=(4.4,2.64),layout='constrained')
    style(ax)
    for a,step,label,color,m,ls in [(target,40,'Разметка','#233751','o','-'),
                                    (mix,40,'Без ограничения','#bc430a','s','--'),
                                    (mix,5,'Шаг 5 с','#007970','^','-.')]:
        y=[30]+[v.item() for v in sequence(a,step)]
        ax.plot(range(9),y,marker=m,color=color,ms=4,lw=1.55,label=label,ls=ls)
    ax.set(xticks=range(9),yticks=range(10,51,10),ylim=(10,51))
    ax.set_ylabel('Зелёный сигнал, с',size=10)
    ax.set_xlabel('Номер цикла',size=10)
    ax.axvline(4.5,color='#8698a5',ls=':',lw=1)
    ax.legend(ncol=3,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,columnspacing=.8,handlelength=1.9)
    fig.savefig(root/'cycles.png',dpi=300)
    plt.close(fig)

def sweep():
    rows=read("scan.csv")
    x=vector_float(rows,'threshold')
    y=vector_float(rows,'all')
    ref=float(read('weights.csv')[50]['all'])
    fig,ax=plt.subplots(figsize=(4.4,2.6),layout='constrained')
    style(ax)
    ax.plot(x,y,color='#064b67',lw=1.6,label='Один порог')
    ax.axhline(ref,color='#b73e0a',ls='--',lw=1.4,label='Два порога, вес 0,50')
    z=np.argmin(y)
    ax.scatter([x[z]],[y[z]],s=22,c='#064b67',zorder=4)
    ax.annotate('Минимум при 0,15',xy=(x[z],y[z]),xytext=(.13,8.4),
                arrowprops={'arrowstyle':'->','color':'#455e70'},fontsize=9)
    ax.set(xlim=(.09,.76),ylim=(5.25,12.4),xticks=np.arange(.1,.76,.1),yticks=range(6,13,2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t,_:f"{t:.1f}".replace('.',',')))
    ax.set_xlabel('Порог уверенности',size=10)
    ax.set_ylabel('Ошибка времени, с',size=10)
    ax.legend(ncol=2,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
    fig.savefig(root/'sweep.png',dpi=300)
    plt.close(fig)

def vector_float(records,k):
    return np.array([float(r[k]) for r in records])

if __name__=="__main__":
    curves()
    sweep()

