"""Phase 06: chronological model selection and separate holdout."""
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, LGBMClassifier
import joblib
from .forecast_v1 import prepare,kaggle_series,metrics,records,seasonal,fit as old_fit,predict as old_predict
ROOT=Path(__file__).resolve().parents[1]
LAGS=(1,2,7,14,21,28,56); WINDOWS=(7,14,28,56)
FEATURES=['dow','month','day','weekend','trend','sin_year','cos_year','holiday','holiday_before','holiday_after']+[f'lag_{i}' for i in LAGS]+[f'mean_{i}' for i in WINDOWS]+[f'std_{i}' for i in (7,28)]
CONFIGS={'lgb_small':dict(n_estimators=200,learning_rate=.035,num_leaves=7,min_child_samples=20,reg_lambda=3),'lgb_balanced':dict(n_estimators=350,learning_rate=.035,num_leaves=15,min_child_samples=15,reg_lambda=2),'lgb_flexible':dict(n_estimators=450,learning_rate=.035,num_leaves=31,min_child_samples=12,reg_lambda=1)}
NAMES={'seasonal_naive':'Seasonal naive','weekly_median':'Median 4 minggu','weekly_mean':'Rata-rata 4 minggu','lgb_small':'LightGBM Small','lgb_balanced':'LightGBM Balanced','lgb_flexible':'LightGBM Flexible','blend':'Blend LightGBM + weekly median','phase05':'LightGBM Phase 05','selected':'Model terpilih'}
def holiday_calendar(store):
    if store is None: return set()
    row=pd.read_csv(ROOT/'data/stores.csv').set_index('store_nbr').loc[int(store)]
    h=pd.read_csv(ROOT/'data/holidays_events.csv'); loc=(h.locale=='National')|((h.locale=='Regional')&(h.locale_name==row.state))|((h.locale=='Local')&(h.locale_name==row.city))
    return set(pd.to_datetime(h.loc[loc & ~h.transferred & h.type.isin(['Holiday','Transfer','Additional','Bridge']),'date']))
def cal(dates,origin,hol):
    d=pd.DatetimeIndex(dates); phase=2*np.pi*d.dayofyear.to_numpy()/365.25
    return np.column_stack([d.dayofweek,d.month,d.day,(d.dayofweek>=5).astype(int),(d-origin).days,np.sin(phase),np.cos(phase),d.isin(hol),(d+pd.Timedelta(days=1)).isin(hol),(d-pd.Timedelta(days=1)).isin(hol)]).astype(float)
def training_features(s,origin,hol):
    f=pd.DataFrame(cal(s.index,origin,hol),index=s.index,columns=FEATURES[:10])
    for i in LAGS: f[f'lag_{i}']=s.shift(i)
    for i in WINDOWS: f[f'mean_{i}']=s.shift(1).rolling(i).mean()
    for i in (7,28): f[f'std_{i}']=s.shift(1).rolling(i).std(ddof=0)
    return f[FEATURES].dropna()
def train_lgb(s,origin,hol,key):
    x=training_features(s,origin,hol); m=LGBMRegressor(**CONFIGS[key],random_state=42,n_jobs=1,verbosity=-1); m.fit(x,np.log1p(s.loc[x.index])); return m
def lgb_forecast(m,s,horizon,origin,hol):
    history=list(s.to_numpy(dtype=float)); dates=pd.date_range(s.index[-1]+pd.Timedelta(days=1),periods=horizon); out=[]
    for c in cal(dates,origin,hol):
        x=np.r_[c,[history[-i] for i in LAGS],[np.mean(history[-i:]) for i in WINDOWS],[np.std(history[-i:]) for i in (7,28)]]
        v=float(max(0,np.expm1(m.booster_.predict(x.reshape(1,-1),num_threads=1)[0]))); history.append(v); out.append(v)
    return np.asarray(out)
def weekly(s,horizon,method):
    a=s.iloc[-28:].to_numpy().reshape(4,7); return np.resize((np.median if method=='weekly_median' else np.mean)(a,axis=0),horizon)
SPARSE = {'croston':'Croston','sba':'SBA','tsb':'TSB','mean56':'Rata-rata 56 hari','zero':'Zero baseline'}
NAMES.update(SPARSE)
def sparse_forecast(s,horizon,key):
    y=s.to_numpy(dtype=float); hits=np.flatnonzero(y>0)
    if key=='zero' or not len(hits): return np.zeros(horizon)
    if key=='mean56': return np.full(horizon,y[-56:].mean())
    alpha=.15; z=y[hits[0]]; q=float(hits[0]+1); last=hits[0]; prob=1/q
    for i in range(last+1,len(y)):
        if key=='tsb': prob += alpha*(float(y[i]>0)-prob)
        if y[i]>0:
            z+=alpha*(y[i]-z); q+=alpha*(i-last-q); last=i
    v=z*prob if key=='tsb' else z/max(q,1e-9)*(1-alpha/2 if key=='sba' else 1)
    return np.full(horizon,max(0,v))
def business_metrics(a,p):
    a=np.asarray(a); p=np.asarray(p); m=metrics(a,p); denom=float(a.sum())
    m.update(wape=float(np.abs(a-p).sum()/denom) if denom else None,bias=float((p-a).sum()/denom) if denom else None,total_actual=denom,total_predicted=float(p.sum()),total_absolute_error=float(abs(p.sum()-denom)))
    return m
def profile(s):
    positive=s[s>0]; adi=len(s)/len(positive) if len(positive) else None
    cv2=float((positive.std(ddof=0)/positive.mean())**2) if len(positive) else None
    kind='no_demand' if adi is None else ('lumpy' if cv2>=.49 else 'intermittent') if adi>=1.32 else ('erratic' if cv2>=.49 else 'smooth')
    return {'kind':kind,'zero_share':float((s==0).mean()),'adi':adi,'cv2':cv2,'nonzero_days':len(positive)}
EXTRA = {'raw_lgb':'LightGBM raw (mean)', 'poisson_lgb':'LightGBM Poisson', 'hurdle':'Two-stage occurrence × size', 'mean28':'Rata-rata 28 hari', 'mean112':'Rata-rata 112 hari', 'mean_blend':'Blend raw + weekly mean'}
NAMES.update(EXTRA)
def fit_extra(s,origin,hol,key):
    x=training_features(s,origin,hol); y=s.loc[x.index].to_numpy(); params=dict(n_estimators=180,learning_rate=.04,num_leaves=7,min_child_samples=20,reg_lambda=4,random_state=42,n_jobs=1,verbosity=-1)
    if key=='hurdle':
        positive=y>0
        if positive.sum()<20 or (~positive).sum()<20: return {'constant':float(y.mean())}
        c=LGBMClassifier(**params); c.fit(x,positive.astype(int)); m=LGBMRegressor(**params); m.fit(x.loc[positive],y[positive]); return {'classifier':c,'size':m}
    if not y.any(): return {'constant':0.0}
    m=LGBMRegressor(**params,objective='poisson' if key=='poisson_lgb' else 'regression'); m.fit(x,y); return {'regressor':m}
def extra_predict(m,s,horizon,origin,hol):
    if 'constant' in m: return np.full(horizon,m['constant'])
    history=list(s.to_numpy(dtype=float)); out=[]; dates=pd.date_range(s.index[-1]+pd.Timedelta(days=1),periods=horizon)
    for c in cal(dates,origin,hol):
        x=np.r_[c,[history[-i] for i in LAGS],[np.mean(history[-i:]) for i in WINDOWS],[np.std(history[-i:]) for i in (7,28)]].reshape(1,-1)
        if 'regressor' in m: v=m['regressor'].booster_.predict(x,num_threads=1)[0]
        else: v=m['classifier'].booster_.predict(x,num_threads=1)[0]*max(0,m['size'].booster_.predict(x,num_threads=1)[0])
        v=float(max(0,v)); history.append(v); out.append(v)
    return np.asarray(out)
def final_forecast(s,horizon,origin,hol,key):
    m=None
    if key in ('raw_lgb','poisson_lgb','hurdle','mean_blend'):
        m=fit_extra(s,origin,hol,'raw_lgb' if key=='mean_blend' else key); p=extra_predict(m,s,horizon,origin,hol)
        if key=='mean_blend': p=(p+weekly(s,horizon,'weekly_mean'))/2
    elif key in ('mean28','mean112'): p=np.full(horizon,s.iloc[-int(key[4:]):].mean())
    elif key in CONFIGS or key=='blend':
        m=train_lgb(s,origin,hol,'lgb_balanced' if key=='blend' else key); p=lgb_forecast(m,s,horizon,origin,hol)
        if key=='blend': p=(p+weekly(s,horizon,'weekly_median'))/2
    elif key in SPARSE: p=sparse_forecast(s,horizon,key)
    elif key=='seasonal_naive': p=seasonal(s,horizon)
    elif key=='phase05': m=old_fit(s,origin); p=old_predict(m,s,horizon,origin).to_numpy()
    else: p=weekly(s,horizon,key)
    return m,p
def predictions(s,horizon,origin,hol):
    p={k:final_forecast(s,horizon,origin,hol,k)[1] for k in ('seasonal_naive','weekly_median','weekly_mean',*CONFIGS,'phase05')}; p['blend']=(p['lgb_balanced']+p['weekly_median'])/2; p.update({k:sparse_forecast(s,horizon,k) for k in SPARSE}); p.update({k:final_forecast(s,horizon,origin,hol,k)[1] for k in EXTRA if k!='mean_blend'}); p['mean_blend']=(p['raw_lgb']+p['weekly_mean'])/2; return p
def run(df,horizon=30,fill_missing=False,source='Upload CSV',model_path=None,store=None,objective='business',holidays=None):
    horizon=int(horizon)
    if horizon not in (7,14,30): raise ValueError('Horizon harus 7, 14, atau 30 hari.')
    s,missing=prepare(df,fill_missing); need=90+4*horizon
    if len(s)<need: raise ValueError(f'Minimal {need} hari histori untuk {horizon} hari prediksi (3 tuning folds + 1 holdout).')
    if objective not in ('rmsle','period_total','business'): raise ValueError('Tujuan evaluasi tidak valid.')
    origin=s.index[0]; hol=holiday_calendar(store) if holidays is None else set(holidays); tuning={}; fold_info=[]
    for j in (4,3,2):
        end=len(s)-(j-1)*horizon; cut=end-horizon; tr=s.iloc[:cut]; val=s.iloc[cut:end]; pp=predictions(tr,horizon,origin,hol)
        fold_info.append({'start':str(val.index[0].date()),'end':str(val.index[-1].date()),'scores':{k:metrics(val,p) for k,p in pp.items()}})
        for k,p in pp.items(): tuning.setdefault(k,[]).append((val.to_numpy(),p))
    leaderboard={k:business_metrics(np.concatenate([a for a,p in pairs]),np.concatenate([p for a,p in pairs])) for k,pairs in tuning.items()}
    for k,pairs in tuning.items():
        b=leaderboard[k]; b['period_total']=float(np.mean([abs(a.sum()-p.sum()) for a,p in pairs])); denom=sum(a.sum() for a,p in pairs)
        b['business']=float((sum(abs(a.sum()-p.sum()) for a,p in pairs)+.5*sum(np.abs(a-p).sum() for a,p in pairs))/max(denom,1e-9))
    legacy=min((k for k in leaderboard if k not in EXTRA),key=lambda k:leaderboard[k]['rmsle'])
    chosen=min(leaderboard,key=lambda k:(leaderboard[k][objective],leaderboard[k]['rmsle']))
    tr=s.iloc[:-horizon]; val=s.iloc[-horizon:]; _,back=final_forecast(tr,horizon,origin,hol,chosen); base=seasonal(tr,horizon); old=final_forecast(tr,horizon,origin,hol,'phase05')[1]
    scores={'selected':business_metrics(val,back),'seasonal_naive':business_metrics(val,base),'phase05':business_metrics(val,old)}
    legacy_back=final_forecast(tr,horizon,origin,hol,legacy)[1]; scores['v3_default']=business_metrics(val,legacy_back)
    for b in scores.values(): b['business']=(b['total_absolute_error']+.5*b['mae']*horizon)/max(b['total_actual'],1e-9)
    score_key={'rmsle':'rmsle','period_total':'total_absolute_error','business':'business'}[objective]
    msel=scores['selected']; reasons=[]
    if msel['wape'] is None: reasons.append('Total aktual nol: WAPE dan bias tidak dapat dievaluasi.')
    else:
        if msel['wape']>.20: reasons.append('WAPE melebihi target internal 20%.')
        if abs(msel['bias'])>.10: reasons.append('Bias absolut melebihi target internal 10%.')
    if msel[score_key]>=scores['seasonal_naive'][score_key]: reasons.append('Tidak mengungguli seasonal naive pada tujuan yang dipilih.')
    if not (s>0).any(): reasons.append('Tidak ada histori penjualan positif.')
    if missing: reasons.append(f'{missing} hari kosong diasumsikan nol; verifikasi sebelum penggunaan.')
    quality={'status':'review_required' if reasons else 'passed_internal_holdout','reasons':reasons,'wape_limit':.20,'abs_bias_limit':.10,'note':'Ambang internal konservatif, bukan standar universal atau persetujuan pembelian otomatis.'} 
    residual=np.concatenate([np.log1p(a)-np.log1p(p) for a,p in tuning[chosen]]); lo,hi=np.quantile(residual,[.1,.9]); lo=min(float(lo),0); hi=max(float(hi),0)
    def band(p): return np.maximum(0,np.expm1(np.log1p(p)+lo)),np.maximum(0,np.expm1(np.log1p(p)+hi))
    bl,bh=band(back); coverage=float(np.mean((val.to_numpy()>=bl)&(val.to_numpy()<=bh)))
    model,future=final_forecast(s,horizon,origin,hol,chosen); low,high=band(future); dates=pd.date_range(s.index[-1]+pd.Timedelta(days=1),periods=horizon)
    if model_path:
        path=Path(model_path); path.parent.mkdir(parents=True,exist_ok=True); joblib.dump({'version':4,'model':model,'selected':chosen,'origin':origin,'history':s,'features':FEATURES,'source':source,'holiday_dates':hol,'interval_log_offsets':[lo,hi],'horizon':horizon},path)
    forecast=[{'date':str(d.date()),'sales':float(p),'lower':float(l),'upper':float(u)} for d,p,l,u in zip(dates,future,low,high)]
    return {'engine_version':4,'quality_gate':quality,'legacy_selected':legacy,'source':source,'horizon':horizon,'history_days':len(s),'missing_filled':missing,'history':records(s),'forecast':forecast,'validation':[{'date':str(d.date()),'actual':float(a),'predicted':float(p),'baseline':float(b),'phase05':float(o)} for d,a,p,b,o in zip(val.index,val,back,base,old)],'metrics':scores,'selected':chosen,'selected_name':NAMES[chosen],'model_names':NAMES,'tuning':leaderboard,'folds':fold_info,'interval_coverage':coverage,'holiday_features':bool(hol),'demand_profile':profile(s),'objective':objective,'candidate_count':len(leaderboard),'business_warnings':(['Seluruh histori nol; tidak ada bukti permintaan positif.'] if not (s>0).any() else [])+(['Histori sangat jarang terjual; gunakan total periode, bukan tanggal lonjakan.'] if profile(s)['kind'] in ('intermittent','lumpy') else [])+(['Model terpilih tidak mengungguli baseline pada tujuan evaluasi holdout.'] if scores['selected'][score_key]>=scores['seasonal_naive'][score_key] else [])+(['RMSLE holdout lebih buruk daripada model Phase 05.'] if scores['selected']['rmsle']>scores['phase05']['rmsle'] else [])+(['WAPE holdout ≥100%; kesalahan absolut setidaknya sebesar total penjualan aktual. Jangan gunakan untuk keputusan otomatis.'] if scores['selected']['wape'] is not None and scores['selected']['wape']>=1 else [])+(['Cakupan rentang di holdout di bawah target nominal 80%.'] if coverage<.8 else []),'forecast_total':float(future.sum()),'last_period_total':float(s.iloc[-horizon:].sum()),'train_end':str(tr.index[-1].date()),'forecast_start':str(dates[0].date())}
def predict_saved(bundle,horizon=None):
    s=bundle['history']; key=bundle['selected']; h=horizon or bundle['horizon']; m=bundle['model']
    if key in ('raw_lgb','poisson_lgb','hurdle','mean_blend'):
        p=extra_predict(m,s,h,bundle['origin'],bundle['holiday_dates'])
        if key=='mean_blend': p=(p+weekly(s,h,'weekly_mean'))/2
    elif key in ('mean28','mean112'): p=np.full(h,s.iloc[-int(key[4:]):].mean())
    elif key in CONFIGS or key=='blend':
        p=lgb_forecast(m,s,h,bundle['origin'],bundle['holiday_dates'])
        if key=='blend': p=(p+weekly(s,h,'weekly_median'))/2
    elif key in SPARSE: p=sparse_forecast(s,h,key)
    elif key=='phase05': p=old_predict(m,s,h,bundle['origin']).to_numpy()
    elif key=='seasonal_naive': p=seasonal(s,h)
    else: p=weekly(s,h,key)
    return p
