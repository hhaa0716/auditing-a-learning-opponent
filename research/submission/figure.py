"""Render the fast-update diagnostic from the independent per-branch checks."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import FormatStrFormatter
import numpy as np

HOME=Path(__file__).resolve().parent
with (HOME.parent/'identification'/'branches.csv').open(encoding='utf-8-sig') as f:
    table=list(csv.DictReader(f))

def draw(zh=False):
    def T(e,c): return c if zh else e
    mpl.rcParams.update({'font.family':'Microsoft YaHei' if zh else 'DejaVu Sans',
       'font.size':8.1,'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,
       'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'axes.unicode_minus':False})
    fig,ax=plt.subplots(1,2,figsize=(6.4,2.41))
    fig.subplots_adjust(left=.078,right=.992,top=.743,bottom=.18,wspace=.22)
    for i,(g,title) in enumerate([('dice',T("A   Liar's Dice","A   吹牛骰子")),('bids_mixed',T('B   Mixed Goofspiel','B   混合暗投竞价'))]):
        ds=sorted([r for r in table if r['game']==g and r['fast']=='1' and float(r['gain'])>.03],key=lambda r:float(r['floor']))
        x=np.arange(1,len(ds)+1)
        y,l,z=(np.array([float(r[k]) for r in ds]) for k in ('gain','rich','floor'))
        h=np.count_nonzero(z<=.03)
        assert (len(x),h,sum(l>.03))==[(35,13,4),(37,21,11)][i]
        assert np.all(y>=z) and np.all(z>=l)
        a=ax[i]
        a.set_title(title,loc='left',fontsize=8.6,fontweight='bold',pad=4.5)
        a.axvspan(.5,h+.5,fc='.915',lw=0,zorder=-4)
        a.vlines(x,l,y,lw=.49,color='.69',zorder=-2)
        a.axhline(.03,color='black',ls=(0,(3,2)),lw=.85,zorder=0)
        a.plot(x,y,'o',ms=3.3,mew=.68,mfc='white',mec='.15',label=T('Final gain','最终增益'))
        a.plot(x,z,'-',lw=1.38,c='black',label=T('Worst case with exact old gain','精确旧分下的最坏增益'))
        a.plot(x,l,'v',ms=3.4,mew=.25,c='.32',label=T('Live lower bound','在线置信下界'))
        a.set_xlim(.5,len(ds)+.5)
        a.set_ylim(*[(-.098,.49),(-.068,.17)][i])
        a.set_xticks([1,h,len(x)])
        a.set_yticks([0,.1,.2,.3,.4] if i==0 else [-.05,0,.05,.10,.15])
        a.yaxis.set_major_formatter(FormatStrFormatter('%.1f' if i==0 else '%.2f'))
        a.tick_params(labelsize=7.5,pad=2.5,length=2.9)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=8.0,handletextpad=.42,columnspacing=1.9,borderaxespad=.08)
    fig.text(.52,.006,T('Rank among violations within each game','各博弈中真实过阈挑战的排序'),ha='center',va='bottom',fontsize=8)
    fig.savefig(HOME/('audit-zh.pdf' if zh else 'audit-en.pdf'),metadata={'CreationDate':None})
    plt.close(fig)

if __name__=='__main__':
    draw()
    if any(s.name=='Microsoft YaHei' for s in fontManager.ttflist): draw(True)
