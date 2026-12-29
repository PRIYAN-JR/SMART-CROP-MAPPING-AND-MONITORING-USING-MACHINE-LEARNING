import requests,time
u='https://zenodo.org/api/records/17274013/files/Datasets.zip/content'
t=time.time(); r=requests.get(u,headers={'Range':'bytes=0-33554431'},stream=True,timeout=(20,180)); print(r.status_code,r.headers.get('Content-Length'),r.headers.get('Retry-After'),flush=True)
n=0
with open('data/raw/uav_small/groundnut_peanut/test.part','wb') as f:
 for b in r.iter_content(4*1024*1024):
  if b: n+=len(b); f.write(b); print(n,round(time.time()-t,1),flush=True)
