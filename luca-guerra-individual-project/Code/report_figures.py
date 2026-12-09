"""Figures for Luca Guerra's individual report. Usage: python report_figures.py <path to Code/> <output folder>"""
import json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os, sys
R = sys.argv[1] if len(sys.argv) > 1 else "Code"      # the group repo's Code/ folder
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)
TXT,TXT2,GRID="#191919","#666666","#e6e6e6"
COL={"whisper-small":"#257de0","wav2vec2-base-960h":"#f47230"}
LAB={"whisper-small":"Whisper Small","wav2vec2-base-960h":"Wav2Vec2 Base 960h"}
MK={"whisper-small":"o","wav2vec2-base-960h":"s"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":GRID,"axes.labelcolor":TXT2,
 "xtick.color":TXT2,"ytick.color":TXT2,"text.color":TXT,"axes.spines.top":False,"axes.spines.right":False,
 "axes.grid":True,"grid.color":GRID,"grid.linewidth":0.8,"axes.axisbelow":True,"savefig.dpi":200})
def save(fig,name): fig.savefig(f"{OUT}/{name}.png",bbox_inches="tight",facecolor="white"); plt.close(fig)

# ---- Figure 1: data preparation pipeline
fig,ax=plt.subplots(figsize=(10,3.6)); ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(0,3.95)
def box(x,y,w,h,title,body,fc="#f4f8fd",ec="#84b9f3"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec=ec,lw=1.2))
    ax.text(x+w/2,y+h-0.22,title,ha="center",va="top",fontsize=9.5,weight="bold",color=TXT)
    ax.text(x+w/2,y+h-0.55,body,ha="center",va="top",fontsize=8,color=TXT2,linespacing=1.35)
def arrow(x1,y1,x2,y2): ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="-|>",color=TXT2,lw=1.1))
box(0.05,2.0,2.1,1.5,"LibriSpeech","dev-clean / test-clean\ndrop clips > 30 s\nround-robin over speakers\n100 dev · 300 test")
box(0.05,0.1,2.1,1.6,"MUSAN","speech: US-gov only\nmusic: no-vocals tracks\nnoise: all files\n50/50 dev/test file split")
box(2.75,0.9,2.2,1.8,"Noise segment","one file per utterance\nand noise type\nrandom crop or loop\nreject near-silent crops")
box(5.55,0.9,2.2,1.8,"SNR mixing","gain g sets 20 / 10 / 0 dB\nsame segment at all SNRs\none global rescale if\npeak > 0.99")
box(8.25,0.9,1.7,1.8,"Outputs","3,600 WAVs\n(16 kHz, mono)\nmixtures.csv\nsummary.json",fc="#eef6f2",ec="#00b894")
arrow(2.15,2.75,2.75,2.1); arrow(2.15,0.9,2.75,1.5); arrow(4.95,1.8,5.55,1.8); arrow(7.75,1.8,8.25,1.8)
ax.text(5,3.82,"Fixed seed 6312 · every random choice keyed on (seed, split, utterance, noise type)",ha="center",fontsize=8.5,color=TXT2,style="italic")
save(fig,"fig1_pipeline")

# ---- Figure 2: noise pools
d=json.load(open(f"{R}/results/data_summary.json"))
types=["speech","music","noise"]; names={"speech":"Background speech\n(US-gov)","music":"Instrumental music","noise":"Environmental noise"}
fig,ax=plt.subplots(figsize=(7,3.4)); x=np.arange(3); w=0.36
for i,(sp,c) in enumerate([("dev","#84b9f3"),("test","#1b64be")]):
    h=[d["musan"][f"{t}/{sp}"]["hours"] for t in types]; n=[d["musan"][f"{t}/{sp}"]["n_files"] for t in types]
    b=ax.bar(x+(i-0.5)*(w+0.02),h,w,color=c,label=sp.capitalize()+" noise files")
    for xi,hi,ni in zip(x+(i-0.5)*(w+0.02),h,n): ax.text(xi,hi+0.4,f"{hi:.1f} h\n{ni} files",ha="center",va="bottom",fontsize=7.5,color=TXT)
ax.set_xticks(x,[names[t] for t in types]); ax.set_ylabel("Hours of audio"); ax.set_ylim(0,25); ax.grid(axis="x",visible=False)
ax.legend(frameon=False,loc="upper right",fontsize=8.5); save(fig,"fig2_noise_pools")

# ---- control data
c=pd.read_csv(f"{R}/reports/asr/denoised_clean_control.csv")
fm=pd.read_csv(f"{R}/reports/asr/final_metrics.csv")
models=["whisper-small","wav2vec2-base-960h"]

# ---- Figure 3: test WER by condition (context)
conds=["Clean","Noisy","Denoised noisy","Denoised clean"]
vals={}
for m in models:
    t=fm[(fm.split=="test")&(fm.model==m)]
    get=lambda cond,nt: float(t[(t.condition==cond)&(t.noise_type==nt)&(t.snr_db==nt)].wer.iloc[0])
    dc=float(c[(c.split=="test")&(c.model==m)&(c.metric=="wer")&(c.estimand=="rate")&(c.condition=="denoised_clean")].estimate.iloc[0])
    vals[m]=[get("clean","none"),get("noisy","all"),get("denoised_noisy","all"),dc]
fig,ax=plt.subplots(figsize=(7.5,3.6)); x=np.arange(4); w=0.36
for i,m in enumerate(models):
    xs=x+(i-0.5)*(w+0.03); ax.bar(xs,[100*v for v in vals[m]],w,color=COL[m],label=LAB[m])
    for xi,v in zip(xs,vals[m]): ax.text(xi,100*v+0.4,f"{100*v:.2f}%",ha="center",va="bottom",fontsize=7.5,color=TXT)
ax.set_xticks(x,conds); ax.set_ylabel("Word error rate (%)"); ax.grid(axis="x",visible=False); ax.set_ylim(0,27)
ax.axvspan(2.55,3.45,color="#f4f8fd",zorder=0); ax.text(3,25.5,"my control",ha="center",fontsize=8,color=TXT2)
ax.legend(frameon=False,loc="upper left",fontsize=8.5); save(fig,"fig3_conditions_test")

# ---- Figure 4: forest plot of change
fig,ax=plt.subplots(figsize=(6.6,3.9)); rows=[]
for sp in ["test","dev"]:
    for m in models:
        for met in ["wer","cer"]:
            r=c[(c.split==sp)&(c.model==m)&(c.metric==met)&(c.estimand=="change_abs")].iloc[0]; rows.append((sp,m,met,r))
ys=np.arange(len(rows))[::-1]
for y,(sp,m,met,r) in zip(ys,rows):
    ax.plot([100*r.ci_low,100*r.ci_high],[y,y],color=COL[m],lw=2,solid_capstyle="round")
    ax.plot(100*r.estimate,y,MK[m],color=COL[m],ms=8,mec="white",mew=1.5)
    ax.text(1.05,y,f"{100*r.estimate:+.2f} pp [{100*r.ci_low:+.2f}, {100*r.ci_high:+.2f}]",va="center",fontsize=9,color=TXT)
ax.axvline(0,color=TXT2,lw=1); ax.set_xlim(-0.45,1.0)
ax.set_yticks(ys,[f"{sp.capitalize()} · {LAB[m]} · {met.upper()}" for sp,m,met,_ in rows],fontsize=9)
ax.set_xlabel("Change, denoised clean − clean (pp); right of 0 = denoising hurt")
ax.grid(axis="y",visible=False); ax.axhline(3.5,color=GRID,lw=1)
save(fig,"fig4_control_change")

# ---- Figure 5: utterance outcomes (test)
fig,ax=plt.subplots(figsize=(6.5,2.9)); cats=["utterances_worse","utterances_better","utterances_unchanged"]; lbl=["More word errors","Fewer word errors","Unchanged"]
x=np.arange(3); w=0.36
for i,m in enumerate(models):
    v=[int(c[(c.split=="test")&(c.model==m)&(c.estimand==k)].estimate.iloc[0]) for k in cats]
    xs=x+(i-0.5)*(w+0.03); ax.bar(xs,v,w,color=COL[m],label=LAB[m])
    for xi,vi in zip(xs,v): ax.text(xi,vi+4,str(vi),ha="center",fontsize=9,color=TXT)
ax.set_xticks(x,lbl); ax.set_ylabel("Test utterances (of 300)"); ax.set_ylim(0,310); ax.grid(axis="x",visible=False)
ax.legend(frameon=False,loc="upper left",fontsize=8.5); save(fig,"fig5_utterance_outcomes")
print("ok")
