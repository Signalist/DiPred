"""Read public Dataverse JSON metadata and a named text README. No velocity file reads."""
import csv,hashlib,json,time
from pathlib import Path
import requests
HERE=Path(__file__).resolve().parent
API='https://dataverse.no/api'

def get(url):
    for attempt in range(4):
        try:
            r=requests.get(url,timeout=(8,15));r.raise_for_status();return r.content
        except requests.RequestException:
            if attempt==3:raise
            time.sleep(1)

def main():
    info=json.loads(get(API+'/datasets/:persistentId?persistentId=doi:10.18710/ZZPUNJ'))['data']['latestVersion'];print(info.keys());print('license',info.get('license'))
    out=[]
    for f in info['files']:
        fp=f['dataFile'];r={k:fp.get(k) for k in ['id','filename','filesize','persistentId','contentType','checksum','restricted','description']};r['description']=f.get('description',r['description']);r['dir']=f.get('directoryLabel');r['restricted']=f.get('restricted');out.append(r)
        if fp['filename']=='00_ReadMe_Exp3.txt':
            assert fp['contentType']=='text/plain' and 1000<fp['filesize']<10000
            doc=get(API+'/access/datafile/'+str(fp['id']));assert hashlib.md5(doc).hexdigest()==fp['checksum']['value'];(HERE/'publisher_experiment3.txt').write_bytes(doc)
    version={k:info.get(k) for k in ('versionNumber','versionMinorNumber','releaseTime','versionState','license','termsOfUse','termsOfAccess','deaccessionNote')};(HERE/'publisher_inventory.json').write_text(json.dumps(dict(dataset='doi:10.18710/ZZPUNJ',version=version,files=out),indent=2)+'\n')
    for f in out:print(f['id'],f['dir'],f['filename'],f['filesize'],f['description'])
if __name__=='__main__':main()
