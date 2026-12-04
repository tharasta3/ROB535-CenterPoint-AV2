"""Generate supplementary AV2 diagnostics from the archived logs and saved predictions.
Run from any directory: python finalize_analysis.py /path/to/rob535-results
Dependencies: numpy, pandas, matplotlib. Only load trusted experiment pickle files.
"""
import sys, re, pickle, io
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(sys.argv[1]); figs=root/'figures'; analysis=root/'analysis'
figs.mkdir(exist_ok=True); analysis.mkdir(exist_ok=True)
# Restrict pickle globals to the NumPy types used by these saved experiment outputs.
class Restricted(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n) in {('numpy.core.multiarray','_reconstruct'),('numpy.core.multiarray','scalar'),('numpy._core.multiarray','_reconstruct'),('numpy._core.multiarray','scalar'),('numpy','ndarray'),('numpy','dtype')}:
            return super().find_class(m,n)
        raise ValueError(f'Unexpected pickle global: {m}.{n}')
def load(p):
    with open(p,'rb') as f: return Restricted(f).load()
def save(fig,name):
    fig.tight_layout(); fig.savefig(figs/(name+'.png'),dpi=220,bbox_inches='tight'); plt.close(fig)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
# Evaluation and training summaries, from printed (rounded) log values.
classes=['Regular_vehicle','Pedestrian','Bicyclist']; tags=['smoke_test','10epoch','20seq_10epoch','20seq_30epoch']
rows=[]
for tag,seq,ep in zip(tags,[1,1,20,20],[1,10,10,30]):
    s=(root/f'eval_holdout_{tag}.log').read_text(errors='replace')
    row={'run':tag,'training_sequences':seq,'epochs':ep,'training_frames':157 if seq==1 else 3135,'validation_frames':1570}
    for c in classes:
        a=re.findall(r'^'+c.upper()+r'\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',s,re.M)[-1]
        for k,v in zip(['AP','ATE','ASE','AOE','CDS'],a):row[c+'_'+k]=float(v)
    for k in ['AP','CDS']:row['three_class_mean_'+k]=np.mean([row[c+'_'+k] for c in classes])
    row['pipeline_ms_per_frame']=1000*float(re.findall(r'sec_per_example: ([\d.]+)',s)[-1]); row['pipeline_fps']=1000/row['pipeline_ms_per_frame']
    for t in ['0.3','0.5','0.7']:row['OpenPCDet_recall_IoU_'+t]=float(re.findall(r'recall_rcnn_'+re.escape(t)+r': ([\d.]+)',s)[-1])
    rows.append(row)
pd.DataFrame(rows).to_csv(analysis/'holdout_metrics.csv',index=False)
losses=[]; gpu=[]; gpu_frames={}
for ep in [10,30]:
    s=(root/f'train_20seq_{ep}epoch.log').read_text(errors='replace')
    pat=r'Train:\s*(\d+)/\d+.*?Loss:\s*([\d.eE+-]+)\s*\(([\d.eE+-]+)\).*?Acc_iter\s+(\d+)'
    # last logged running-average loss per epoch
    last={}
    for e,l,avg,step in re.findall(pat,s):last[int(e)]={'run_epochs':ep,'epoch':int(e),'step':int(step),'epoch_mean_loss_logged':float(avg)}
    assert len(last)==ep,(ep,len(last))
    losses+=list(last.values())
    start=pd.Timestamp(re.search(r'^(\d{4}-\d\d-\d\d [\d:,]+).*Start training',s,re.M)[1].replace(',','.'))
    end=pd.Timestamp(re.search(r'^(\d{4}-\d\d-\d\d [\d:,]+).*End training',s,re.M)[1].replace(',','.'))
    df=pd.read_csv(root/f'gpu_20seq_{ep}epoch.csv'); df.columns=df.columns.str.strip(); df['timestamp']=pd.to_datetime(df.timestamp.str.strip())
    for c in df.columns[1:]:df[c]=pd.to_numeric(df[c].astype(str).str.extract(r'^\s*([\d.]+)')[0],errors='coerce')
    df['minutes']=(df.timestamp-df.timestamp.iloc[0]).dt.total_seconds()/60
    gpu_frames[ep]=df
    for phase,part in [('all_samples',df),('training_only',df[(df.timestamp>=start)&(df.timestamp<=end)])]:
        g={'run_epochs':ep,'phase':phase,'samples':len(part),'training_wall_seconds':(end-start).total_seconds(),'reported_total_wall_seconds':{10:1671.308,30:4868.099}[ep]}
        assert len(part)>0
        for c in ['utilization.gpu [%]','memory.used [MiB]','power.draw [W]','temperature.gpu']:
            g[c+'_mean']=part[c].mean(); g[c+'_peak']=part[c].max()
        # trapezoidal integration using actual sample timestamps; covers sampled interval only
        g['sampled_gpu_energy_kWh']=np.trapz(part['power.draw [W]'],(part.timestamp-part.timestamp.iloc[0]).dt.total_seconds())/3600000
        gpu.append(g)
pd.DataFrame(gpu).to_csv(analysis/'gpu_summary.csv',index=False)
loss=pd.DataFrame(losses); loss.to_csv(analysis/'epoch_loss.csv',index=False)
fig,ax=plt.subplots(figsize=(7.4,4.3))
for ep in [10,30]:
    d=loss[loss.run_epochs==ep]; ax.plot(d.epoch,d.epoch_mean_loss_logged,marker='o',markersize=3,label=f'{ep}-epoch run')
ax.set(xlabel='Epoch',ylabel='Logged epoch-average training loss',title='CenterPoint training convergence (20 sequences)'); ax.legend(); ax.grid(alpha=.2);save(fig,'training_loss')
fig,axs=plt.subplots(3,1,figsize=(8.5,8),sharex=True)
for ax,col,lab in zip(axs,['utilization.gpu [%]','memory.used [MiB]','power.draw [W]'],['GPU utilization (%)','Device VRAM (GiB)','GPU power (W)']):
    for ep,d in gpu_frames.items():
        y=d[col]/1024 if 'memory' in col else d[col];ax.plot(d.minutes,y.rolling(30,min_periods=1).mean(),label=f'{ep} epochs',alpha=.9)
    ax.set_ylabel(lab);ax.grid(alpha=.2)
axs[0].legend();axs[0].set_title('RTX 4090 telemetry (30-s rolling mean)');axs[-1].set_xlabel('Elapsed monitoring time (min)');save(fig,'gpu_telemetry')
# Custom recall analysis: NOT AV2 AP. Greedy score-ordered one-to-one XY center matching.
infos=load(root/'handoff/argo2_infos_val.pkl'); preds=load(root/'handoff/holdout_predictions.pkl'); lookup={str(p['frame_id']):p for p in preds}
assert len(infos)==len(lookup)==1570 and set(lookup)=={str(i['sample_idx']) for i in infos}
counts=Counter(); occlusion=Counter(); diagnostics=[]
for info in infos:
    a=info['annos']; xyz=np.asarray(a['location']); names=np.asarray(a['name']); num=np.asarray(a['num_points_in_gt']); dist=np.linalg.norm(xyz[:,:2],axis=1)
    occlusion.update(np.asarray(a['occluded']).tolist())
    p=lookup[str(info['sample_idx'])]; pn=np.asarray(p['name']); scores=np.asarray(p['score']); pxy=np.asarray(p['boxes_lidar'])[:,:2]
    for c in classes:
        ids=np.flatnonzero((names==c)&(dist<=51.2)&(xyz[:,2]>=-2)&(xyz[:,2]<=4)&(num>0))
        used=set(); pp=np.flatnonzero((pn==c)&(scores>=.3)); pp=pp[np.argsort(-scores[pp],kind='stable')]
        for j in pp:
            left=np.array([i for i in ids if i not in used],dtype=int)
            if len(left):
                dd=np.linalg.norm(xyz[left,:2]-pxy[j],axis=1); k=int(np.argmin(dd))
                if dd[k]<=2:used.add(int(left[k]))
        for i in ids:
            d='0–20 m' if dist[i]<20 else '20–35 m' if dist[i]<35 else '35–51.2 m'
            b='1–5' if num[i]<=5 else '6–20' if num[i]<=20 else '21+'
            for kind,bin_ in [('distance',d),('points',b)]:
                counts[c,kind,bin_,'gt']+=1;counts[c,kind,bin_,'matched']+=int(i in used)
            diagnostics.append({'frame_id':str(info['sample_idx']),'uuid':info['uuid'],'class':c,'distance_m':dist[i],'point_count':int(num[i]),'matched':int(i in used)})
records=[]
for c in classes:
    for kind,bins in [('distance',['0–20 m','20–35 m','35–51.2 m']),('points',['1–5','6–20','21+'])]:
        for b in bins:
            n=counts[c,kind,b,'gt'];m=counts[c,kind,b,'matched'];records.append({'class':c,'stratification':kind,'bin':b,'ground_truth':n,'matched':m,'recall':m/n if n else np.nan})
d=pd.DataFrame(records);d.to_csv(analysis/'distance_point_recall.csv',index=False)
pd.DataFrame(diagnostics).to_csv(analysis/'per_annotation_diagnostic.csv',index=False)
(analysis/'occlusion_check.txt').write_text(f'All archived holdout annotation occluded values (including all categories): {dict(occlusion)}\nNo meaningful stratification if constant. Point counts are a sparsity proxy, not an occlusion label.\n')
for kind in ['distance','points']:
    fig,ax=plt.subplots(figsize=(7.6,4.5)); sub=d[d.stratification==kind]; bins=sub.bin.unique(); x=np.arange(len(bins));width=.24
    for j,c in enumerate(classes):
        t=sub[sub['class']==c]; bars=ax.bar(x+(j-1)*width,100*t.recall,width,label=c.replace('_',' '));
        ax.bar_label(bars,labels=[f'{int(n):,}' for n in t.ground_truth],padding=3,fontsize=8)
    ax.set_xticks(x,bins);ax.set_ylim(0,110);ax.set_ylabel('Diagnostic center-match recall (%)');ax.set_xlabel('Ground-truth center distance' if kind=='distance' else 'LiDAR points per ground-truth box');ax.set_title('Recall by '+('distance' if kind=='distance' else 'point count')+' (labels = GT counts)');ax.legend(loc='upper right',fontsize=9);save(fig,'recall_by_'+kind)
print(pd.DataFrame(gpu).to_string(index=False));print(loss.groupby('run_epochs').tail(1).to_string(index=False));print(d.to_string(index=False));print('Occlusion:',occlusion)
