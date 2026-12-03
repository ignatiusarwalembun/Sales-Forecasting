"""Predefined diverse series; compare V4 business objective with V3 default RMSLE."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from src.forecast import run
CASES=[(40,'HARDWARE'),(10,'HARDWARE'),(1,'GROCERY I'),(30,'PRODUCE'),(1,'BOOKS'),(8,'BEVERAGES'),(15,'DAIRY'),(25,'BREAD/BAKERY'),(44,'MEATS'),(54,'CLEANING'),(5,'AUTOMOTIVE'),(23,'SCHOOL AND OFFICE SUPPLIES')]
def one(x):
 (store,family),df=x
 r=run(df,30,True,f'{store} {family}',store=store,objective='business')
 row={'store':store,'family':family,'model':r['selected_name'],'legacy_selected':r['legacy_selected'],'profile':r['demand_profile'],'scores':r['metrics'],'coverage':r['interval_coverage'],'quality_gate':r['quality_gate']}
 print(store,family,r['selected_name'],r['metrics']['selected']['wape'],r['metrics']['selected']['bias'],flush=True)
 return row
if __name__=='__main__':
 d=pd.read_csv('data/train.csv',usecols=['date','store_nbr','family','sales']); tasks=[((s,f),d.loc[(d.store_nbr==s)&(d.family==f),['date','sales']]) for s,f in CASES];del d
 with ProcessPoolExecutor(max_workers=4) as ex: results=list(ex.map(one,tasks))
 Path('reports/v4_benchmark.json').write_text(json.dumps(results,indent=2,allow_nan=False))
