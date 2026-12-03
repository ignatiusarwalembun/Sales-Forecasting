from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse,json,threading,webbrowser,io,logging
from urllib.parse import urlsplit
import pandas as pd
from src.business import ROOT,read_file,preview,create_run,list_runs,run_folder
LOCK=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def send(self,data,status=200,ctype='application/json',name=None):
        if isinstance(data,str): data=data.encode('utf-8')
        self.send_response(status); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.send_header('X-Frame-Options','DENY'); self.send_header('Referrer-Policy','no-referrer'); self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        if name:self.send_header('Content-Disposition',f'attachment; filename="{name}"')
        self.end_headers(); self.wfile.write(data)
    def js(self,obj,status=200):self.send(json.dumps(obj,allow_nan=False),status)
    def allowed(self):
        return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
    def do_GET(self):
        if not self.allowed():return self.js({'error':'Host tidak diizinkan'},403)
        path=urlsplit(self.path).path
        try:
            if path=='/':self.send((ROOT/'dashboard/index.html').read_bytes(),ctype='text/html; charset=utf-8')
            elif path=='/api/options':self.send((ROOT/'dashboard/options.json').read_bytes())
            elif path=='/api/runs':self.js(list_runs())
            elif path=='/api/latest':self.js(None) # business data never opens implicitly
            elif path=='/sample.csv':self.send((ROOT/'dashboard/sample.csv').read_bytes(),ctype='text/csv',name='sample_synthetic.csv')
            elif path=='/template.csv':self.send('date,sales,branch,product\n2026-01-01,12,Jakarta,SKU001\n2026-01-02,0,Jakarta,SKU001\n',ctype='text/csv',name='template.csv')
            elif path.startswith('/api/run/'):
                parts=path.split('/'); folder=run_folder(parts[3]); file=parts[4] if len(parts)==5 else 'result.json'
                if file=='report.xlsx':
                    r=json.loads((folder/'result.json').read_text()); out=io.BytesIO()
                    with pd.ExcelWriter(out,engine='openpyxl') as w:
                        pd.DataFrame(r['forecast']).to_excel(w,sheet_name='Forecast',index=False)
                        pd.DataFrame(r['validation']).to_excel(w,sheet_name='Holdout',index=False)
                        pd.DataFrame(r['metrics']).T.to_excel(w,sheet_name='Metrics')
                        pd.DataFrame(r['tuning']).T.to_excel(w,sheet_name='Tuning')
                        if r.get('quality_gate'):
                            gate=r['quality_gate']; pd.DataFrame([{'status':gate['status'],'reason':reason} for reason in (gate['reasons'] or ['Ambang internal holdout terpenuhi; tetap perlu pilot.'])]).to_excel(w,sheet_name='Quality',index=False)
                        pd.DataFrame([{'field':k,'value':("'"+str(r[k]) if str(r[k]).startswith(('=','+','-','@')) else str(r[k]))} for k in ('company','branch','product','unit','horizon','selected_name','objective','created_at','interval_coverage')]).to_excel(w,sheet_name='Context',index=False)
                    self.send(out.getvalue(),ctype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',name='forecast_report.xlsx')
                elif file in ('result.json','forecast.csv','model.pkl'):
                    ct={'result.json':'application/json','forecast.csv':'text/csv','model.pkl':'application/octet-stream'}[file]; self.send((folder/file).read_bytes(),ctype=ct,name=None if file=='result.json' else file)
                else:self.js({'error':'Not found'},404)
            else:self.js({'error':'Not found'},404)
        except (ValueError,FileNotFoundError,IndexError):self.js({'error':'Run tidak ditemukan'},404)
    def do_POST(self):
        if not self.allowed() or self.headers.get('Origin') not in (None,f'http://{self.headers.get("Host")}') or self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.js({'error':'Request tidak diizinkan'},403)
        if self.path not in ('/api/preview','/api/train','/api/delete'):return self.js({'error':'Not found'},404)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=15_000_000:raise ValueError('Request maksimal 15 MB.')
            q=json.loads(self.rfile.read(n));
            if not isinstance(q,dict):raise ValueError('Request tidak valid.')
            if self.path=='/api/preview':return self.js(preview(read_file(q)))
            if self.path=='/api/train' and q.get('mode')=='kaggle' and not all((ROOT/'data'/f).is_file() for f in ('train.csv','stores.csv','holidays_events.csv')):
                raise ValueError('Favorita demo data is not installed. See data/README.md or use Company data with the synthetic sample CSV.')
            if not LOCK.acquire(blocking=False):return self.js({'error':'Training sedang berlangsung. Coba kembali setelah selesai.'},409)
            try:
                if self.path=='/api/delete':
                    import shutil; shutil.rmtree(run_folder(str(q['run_id']))); r={'deleted':True}
                else:r=create_run(q)
            finally:LOCK.release()
            self.js(r)
        except (ValueError,KeyError,TypeError,FileNotFoundError,pd.errors.ParserError) as e:self.js({'error':str(e)},400)
        except Exception:
            logging.exception('Request gagal'); self.js({'error':'Proses gagal. Lihat terminal untuk detail.'},500)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=8501); p.add_argument('--no-browser',action='store_true'); a=p.parse_args(); server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler); url=f'http://127.0.0.1:{a.port}'; print('RADIUUS ML-001:',url,flush=True)
    if not a.no_browser:webbrowser.open(url)
    server.serve_forever()
