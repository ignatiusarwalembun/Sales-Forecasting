"""Validate company files and keep separate immutable experiment folders."""
import base64, io, json, re, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np
from .forecast import ROOT, run, kaggle_series
RUNS=ROOT/'workspace'/'runs'
MAX_BYTES=10_000_000
ALIASES={'tanggal':'date','penjualan':'sales','jumlah':'sales','produk':'product','sku':'product','cabang':'branch','toko':'branch'}
def read_file(q):
    name=str(q.get('filename','')).lower()
    if name.endswith('.xlsx'):
        raw=base64.b64decode(q.get('data',''),validate=True)
        if len(raw)>MAX_BYTES: raise ValueError('File maksimal 10 MB.')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sum(x.file_size for x in z.infolist())>100_000_000: raise ValueError('Workbook terlalu besar setelah ekstraksi.')
        df=pd.read_excel(io.BytesIO(raw),engine='openpyxl',dtype=object)
    elif name.endswith('.csv'):
        raw=q.get('csv','');
        if len(raw.encode())>MAX_BYTES: raise ValueError('File maksimal 10 MB.')
        df=pd.read_csv(io.StringIO(raw),sep=None,engine='python',dtype=object)
    else: raise ValueError('Gunakan CSV atau XLSX.')
    if len(df)>500000 or df.empty: raise ValueError('File harus berisi 1–500.000 baris.')
    df.columns=[ALIASES.get(str(c).strip().lower(),str(c).strip().lower()) for c in df.columns]
    if df.columns.duplicated().any(): raise ValueError('Nama kolom duplikat setelah normalisasi.')
    if not {'date','sales'}<=set(df.columns): raise ValueError('Kolom wajib: date, sales (atau tanggal, penjualan).')
    date=df.date.map(lambda x:x.strftime('%Y-%m-%d') if isinstance(x,(datetime,pd.Timestamp)) else str(x).strip())
    dt=pd.to_datetime(date,format='%Y-%m-%d',errors='coerce'); v=pd.to_numeric(df.sales,errors='coerce')
    if dt.isna().any() or v.isna().any() or not np.isfinite(v).all() or (v<0).any() or (v>1e12).any(): raise ValueError('Tanggal wajib YYYY-MM-DD atau tanggal Excel; sales wajib angka nonnegatif dan tidak kosong.')
    df['date']=dt.dt.strftime('%Y-%m-%d'); df['sales']=v
    for c in ('branch','product'):
        if c not in df: df[c]='Total'
        if df[c].isna().any(): raise ValueError(f'Kolom {c} tidak boleh kosong.')
        df[c]=df[c].astype(str).str.strip()
        if (df[c]=='').any() or (df[c].str.len()>120).any(): raise ValueError(f'Kolom {c} harus 1–120 karakter.')
    return df[['date','sales','branch','product']]
def preview(df):
    groups=[]
    for (b,p),g in df.groupby(['branch','product'],sort=True):
        days=(pd.Timestamp(g.date.max())-pd.Timestamp(g.date.min())).days+1
        groups.append({'branch':b,'product':p,'rows':len(g),'days':days,'missing':days-g.date.nunique(),'start':g.date.min(),'end':g.date.max(),'duplicate_dates':len(g)-g.date.nunique()})
        if len(groups)>500: raise ValueError('Maksimum 500 kombinasi cabang/produk per file; pecah file.')
    return {'rows':len(df),'groups':groups}
def clean_label(x,default): return (str(x or default).strip() or default)[:120]
def create_run(q):
    horizon=int(q.get('horizon',30)); objective=q.get('objective','business'); mode=q.get('mode')
    if mode=='kaggle':
        store=int(q['store']); family=str(q['family']); df=kaggle_series(store,family); company='Favorita (demo)'; branch=str(store); product=family; fill=True; unit='satuan dataset'; source=f'Favorita | Toko {store} | {family}'
    elif mode=='csv':
        store=None; data=read_file(q); branch=str(q.get('branch','Total')); product=str(q.get('product','Total')); df=data.loc[(data.branch==branch)&(data['product']==product),['date','sales']]
        if df.empty: raise ValueError('Pilih kombinasi cabang dan produk yang tersedia.')
        company=clean_label(q.get('company'),'Bisnis lokal'); unit=clean_label(q.get('unit'),'unit'); fill=q.get('fill') is True; source=f'{company} | {branch} | {product}'
    else: raise ValueError('Sumber tidak valid.')
    run_id=uuid.uuid4().hex; folder=RUNS/run_id; folder.mkdir(parents=True)
    try:
        r=run(df,horizon,fill,source,folder/'model.pkl',store=store,objective=objective)
        r.update(run_id=run_id,created_at=datetime.now(timezone.utc).isoformat(),company=company,branch=branch,product=product,unit=unit,mode=mode)
        pd.DataFrame(r['forecast']).to_csv(folder/'forecast.csv',index=False)
        (folder/'result.json').write_text(json.dumps(r,allow_nan=False),encoding='utf-8')
        return r
    except BaseException:
        import shutil; shutil.rmtree(folder,ignore_errors=True); raise
def list_runs():
    out=[]
    for p in RUNS.glob('*/result.json'):
        r=json.loads(p.read_text(encoding='utf-8')); out.append({k:r[k] for k in ('run_id','created_at','company','branch','product','horizon','selected_name','mode')})
    return sorted(out,key=lambda x:x['created_at'],reverse=True)
def run_folder(rid):
    if not re.fullmatch('[0-9a-f]{32}',rid): raise ValueError('ID tidak valid.')
    p=RUNS/rid
    if not (p/'result.json').is_file(): raise FileNotFoundError('Run tidak ditemukan.')
    return p
