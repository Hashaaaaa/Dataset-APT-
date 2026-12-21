import pandas as pd,numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score,matthews_corrcoef
d=pd.read_csv('flows.csv.gz',low_memory=False)
assert len(d)==373272 and d.Packets.sum()==9909078 and not d.duplicated(['Capture','RowInCapture']).any()
assert (d.dropna(subset=['Pair']).groupby('Pair').size()==2).sum()==81
report=[];measures=[];pred=[]
s=pd.read_csv('ssh.csv',keep_default_na=False)
s=s[s.Capture.str.endswith('_SPAN')].copy()
s=s.sort_values(['Capture','SourceGroup','ServerGroup','StartOffset_s'])
for w in [5,10,30,60]:
 for _,g in s.groupby(['Capture','SourceGroup','ServerGroup']):
  t=g.StartOffset_s.to_numpy()
  s.loc[g.index,'Starts'+str(w)]=np.arange(len(t))+1-np.searchsorted(t,t-w,side='right')
 for (c,trial,role,label),g in s.groupby(['Capture','Trial','SourceGroup','Label']):
  z=g['Starts'+str(w)]
  report.append([c,trial,role,label,w,len(z),z.median(),z.max()])
pd.DataFrame(report,columns='Capture Trial Role Label Seconds Rows MedianStarts MaxStarts'.split()).to_csv('window_summary.csv',index=False)
s.to_csv('ssh_windows.csv',index=False)
normal=s.Label.eq('Baseline')
test=s[(normal&(s.TimeBlock30m>=48))|s.Trial.eq('B')]
y=test.Trial.eq('B').astype(int)
assert len(y)==127 and y.sum()==25
for group in ['Victim','Admin','Both']:
 tr=s[(normal&(s.TimeBlock30m<48))|(s.Trial.eq('A')&((s.SourceGroup==group)|(group=='Both')))]
 for w in [0,5,10,30,60]:
  cols=['Packets','FrameBytes','Duration_s']+(['Starts'+str(w)] if w else [])
  sc=StandardScaler()
  X=sc.fit_transform(np.log1p(tr[cols]));T=sc.transform(np.log1p(test[cols]))
  for model in [RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42),LogisticRegression(class_weight='balanced',max_iter=2000)]:
   name=type(model).__name__
   p=model.fit(X,tr.Trial.eq('A').astype(int)).predict(T)
   measures.append([group,w,name,len(tr),*confusion_matrix(y,p).ravel(),accuracy_score(y,p),f1_score(y,p,average='macro'),matthews_corrcoef(y,p)])
   pred.append(test[['Capture','RowInCapture']].assign(Group=group,Seconds=w,Model=name,Target=y,Prediction=p))
m=pd.DataFrame(measures,columns='AssumedTrialASources Seconds Model Train TN FP FN TP Accuracy MacroF1 MCC'.split())
m.to_csv('metrics.csv',index=False)
pd.concat(pred).to_csv('predictions.csv',index=False)
print(m[(m.Seconds==0)|(m.AssumedTrialASources=='Victim')].round(3).to_string(index=False))
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
strict=[]
for w in [0,5,10,30,60]:
    cols=['Packets','FrameBytes','Duration_s']+(['Starts'+str(w)] if w else [])
    base=s[normal&(s.TimeBlock30m<48)]
    scale=StandardScaler()
    X=scale.fit_transform(np.log1p(base[cols]))
    T=scale.transform(np.log1p(test[cols]))
    model=IsolationForest(n_estimators=300,random_state=42).fit(X)
    k=NearestNeighbors(n_neighbors=5).fit(X)
    for modelname,train,score in [('IsolationForest',-model.score_samples(X),-model.score_samples(T)),('5-NN',k.kneighbors()[0][:,-1],k.kneighbors(T)[0][:,-1])]:
        threshold=np.quantile(train,.95)
        p=score>threshold
        strict.append([w,modelname,threshold,*confusion_matrix(y,p).ravel(),accuracy_score(y,p),f1_score(y,p,average='macro'),matthews_corrcoef(y,p)])
r=pd.DataFrame(strict,columns='Seconds Model Threshold TN FP FN TP Accuracy MacroF1 MCC'.split())
r.to_csv('strict.csv',index=False)
print(r.round(4).to_string(index=False))
sample=s[(s.Label=='Baseline')|s.EvidenceTier.isin(['B_confirmed','A_supported'])].copy()
sample['Target']=sample.EvidenceTier.ne('Unpaired').astype(int)
sample['Split']=np.where((sample.EvidenceTier=='A_supported')|((sample.Label=='Baseline')&(sample.TimeBlock30m<48)),'train','test')
assert len(sample)==294 and (sample.Split=='train').sum()==167
sample.to_csv('ssh294.csv',index=False)
m[m.AssumedTrialASources=='Victim'].to_csv('supported_metrics.csv',index=False)
for table,kind in [(r,'strict'),(m,'conditional')]:
 table['Regime']=kind
 if kind=='strict':table['AssumedTrialASources']='None';table['Train']=143
allm=pd.concat([r,m],ignore_index=True)
for k,t in allm.iterrows():
 tn,fp,fn,tp=[int(t[col]) for col in ['TN','FP','FN','TP']]
 for name,value in dict(Precision=tp/(tp+fp) if tp+fp else 0,Recall=tp/(tp+fn),Specificity=tn/(tn+fp),FPR=fp/(fp+tn),FNR=fn/(fn+tp),AttackF1=2*tp/(2*tp+fp+fn),BalancedAccuracy=(tp/(tp+fn)+tn/(tn+fp))/2).items():allm.loc[k,name]=value
allm.to_csv('Evaluation_40.csv',index=False)
