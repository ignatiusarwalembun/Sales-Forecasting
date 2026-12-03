"""Daily single-series LightGBM forecasting; no future observed features."""
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

ROOT = Path(__file__).resolve().parents[1]
LAGS = (1, 7, 14, 28)
WINDOWS = (7, 14, 28)
FEATURES = ['dow','month','day','weekend','trend'] + [f'lag_{i}' for i in LAGS] + [f'mean_{i}' for i in WINDOWS]

def prepare(df, fill_missing=False):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {'date','sales'}.issubset(df.columns):
        raise ValueError('CSV wajib memiliki kolom date dan sales. Gunakan tanggal YYYY-MM-DD.')
    if df.empty or len(df)>500000: raise ValueError('CSV harus berisi 1–500.000 baris.')
    dates = pd.to_datetime(df['date'], format='%Y-%m-%d', errors='coerce')
    vals = pd.to_numeric(df['sales'], errors='coerce')
    if dates.isna().any() or vals.isna().any() or not np.isfinite(vals).all() or (vals<0).any() or (vals>1e12).any():
        raise ValueError('Tanggal wajib YYYY-MM-DD; sales harus angka hingga 1 triliun, nonnegatif dan tidak kosong.')
    s = pd.Series(vals.to_numpy(dtype=float), index=dates).groupby(level=0).sum().sort_index()
    if (s.index[-1]-s.index[0]).days>7300: raise ValueError('Rentang histori maksimal 20 tahun.')
    full = s.asfreq('D'); missing = int(full.isna().sum())
    if missing and not fill_missing: raise ValueError(f'Ada {missing} hari kosong. Lengkapi data atau pilih isi nol hanya jika memang tidak ada penjualan.')
    s = full.fillna(0)
    return s, missing

def kaggle_series(store, family):
    if not 1<=int(store)<=54: raise ValueError('Nomor toko harus 1–54.')
    chunks = []
    for d in pd.read_csv(ROOT/'data/train.csv', usecols=['date','store_nbr','family','sales'], chunksize=200000):
        chunks.append(d.loc[(d.store_nbr==int(store)) & (d.family==family), ['date','sales']])
    data = pd.concat(chunks, ignore_index=True)
    if data.empty: raise ValueError('Kategori/toko tidak ditemukan.')
    return data

def features(s, origin):
    f = pd.DataFrame(index=s.index)
    f['dow']=s.index.dayofweek; f['month']=s.index.month; f['day']=s.index.day
    f['weekend']=(s.index.dayofweek>=5).astype(int); f['trend']=(s.index-origin).days
    for i in LAGS: f[f'lag_{i}']=s.shift(i)
    for i in WINDOWS: f[f'mean_{i}']=s.shift(1).rolling(i).mean()
    return f[FEATURES]

def fit(s, origin):
    f=features(s,origin).dropna(); y=np.log1p(s.loc[f.index])
    model=LGBMRegressor(n_estimators=250, learning_rate=.035, num_leaves=15, min_child_samples=10, reg_lambda=1, random_state=42, n_jobs=2, verbosity=-1)
    model.fit(f,y)
    return model

def predict(model, s, horizon, origin):
    hist=s.copy(); out=[]
    for _ in range(horizon):
        dt=hist.index[-1]+pd.Timedelta(days=1)
        hist.loc[dt]=np.nan
        x=features(hist.iloc[-29:],origin).iloc[[-1]]
        v=float(np.maximum(0,np.expm1(model.predict(x)[0])))
        hist.loc[dt]=v; out.append((dt,v))
    return pd.Series(dict(out),dtype=float)

def seasonal(s,horizon):
    return np.resize(s.iloc[-7:].to_numpy(),horizon)

def metrics(actual, pred):
    a=np.asarray(actual); p=np.asarray(pred)
    return {'mae':float(mean_absolute_error(a,p)), 'rmse':float(np.sqrt(mean_squared_error(a,p))), 'rmsle':float(np.sqrt(np.mean((np.log1p(a)-np.log1p(p))**2)))}

def records(s):
    return [{'date':d.strftime('%Y-%m-%d'),'sales':float(v)} for d,v in s.items()]

def run(df,horizon=30,fill_missing=False,source='Upload CSV', model_path=None):
    horizon=int(horizon)
    if horizon not in (7,14,30): raise ValueError('Horizon harus 7, 14, atau 30 hari.')
    s,missing=prepare(df,fill_missing)
    if len(s)<90+horizon: raise ValueError(f'Minimal {90+horizon} hari histori untuk horizon {horizon} hari.')
    origin=s.index[0]; tr=s.iloc[:-horizon]; val=s.iloc[-horizon:]
    m=fit(tr,origin); back=predict(m,tr,horizon,origin); base=seasonal(tr,horizon)
    scores={'lightgbm':metrics(val,back),'seasonal_naive':metrics(val,base)}
    final=fit(s,origin); future=predict(final,s,horizon,origin)
    if model_path:
        path=Path(model_path); path.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump({'model':final,'origin':origin,'history':s,'features':FEATURES,'source':source,'lags':LAGS,'windows':WINDOWS},path)
    return {'source':source,'horizon':horizon,'history_days':len(s),'missing_filled':missing,'history':records(s),'forecast':records(future),'validation':[{'date':d.strftime('%Y-%m-%d'),'actual':float(a),'predicted':float(p),'baseline':float(b)} for d,a,p,b in zip(val.index,val,back,base)],'metrics':scores,'forecast_total':float(future.sum()),'last_period_total':float(s.iloc[-horizon:].sum()),'train_end':tr.index[-1].strftime('%Y-%m-%d'),'forecast_start':future.index[0].strftime('%Y-%m-%d')}
