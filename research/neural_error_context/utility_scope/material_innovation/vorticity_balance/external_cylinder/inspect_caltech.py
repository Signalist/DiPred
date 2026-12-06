"""Read published file metadata and HDF5 object headers, without indexing velocity arrays."""

import hashlib
import io
import json
from pathlib import Path

import h5py
import requests

SITE = "https://data.caltech.edu"
RECORD = "g2z1f-nex65"
FILES = ("Re_1890.h5","Re_2520.h5")
PAGE = 4096
LIMIT = 262144
HERE = Path(__file__).resolve().parent


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


class HeaderReader(io.RawIOBase):
    def __init__(self, url, length):
        self.url = url
        self.length = length
        self.offset = 0
        self.cache = {}
        self.downloaded = 0
        self.headers = []
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        if whence==io.SEEK_CUR:
            offset += self.offset
        elif whence==io.SEEK_END:
            offset += self.length
        elif whence!=io.SEEK_SET:
            raise ValueError("unsupported offset mode")
        if offset<0:
            raise ValueError("negative metadata offset")
        self.offset = offset
        return offset

    def fetch(self, index):
        if index not in self.cache:
            stop = min(index+PAGE,self.length)-1
            if self.downloaded+stop-index+1>LIMIT:
                raise OSError("metadata transfer budget exhausted")
            header = {"Range":f"bytes={index}-{stop}","Accept-Encoding":"identity"}
            with self.session.get(self.url,headers=header,stream=True,timeout=(8,20)) as r:
                expected=f"bytes {index}-{stop}/{self.length}"
                if r.status_code!=206 or r.headers.get("Content-Range")!=expected:
                    raise OSError(f"unexpected ranged metadata response: {r.status_code}")
                data = r.raw.read(stop-index+1)
                if len(data)!=stop-index+1:
                    raise OSError("partial metadata read")
            self.downloaded+=len(data)
            self.headers.append(dict(byte_range=[index,stop],sha256=sha(data)))
            self.cache[index]=data
        return self.cache[index]

    def readinto(self, target):
        start,stop = self.offset,min(self.offset+len(target),self.length)
        count=0
        while start<stop:
            batch=start//PAGE*PAGE
            page=self.fetch(batch)
            length=min(stop-start,batch+PAGE-start)
            target[count:count+length] = page[start-batch:start-batch+length]
            start+=length
            count+=length
        self.offset+=count
        return count

    def close(self):
        self.session.close()
        super().close()


def metadata(name, stamp):
    url = f"{SITE}/records/{RECORD}/files/{name}"
    with HeaderReader(url,stamp["size"]) as remote:
        with h5py.File(remote,"r") as f:
            fields={}
            def inspect(path, element):
                if isinstance(element,h5py.Dataset):
                    fields[path]=dict(shape=element.shape,dtype=str(element.dtype),chunks=element.chunks,
                                      compression=element.compression,attributes=sorted(element.attrs))
            f.visititems(inspect)
            report=dict(dataset_fields=fields,root_attributes=sorted(f.attrs))
        return dict(stamp,public_url=url,hdf5_schema_verified=True,header_bytes=remote.downloaded,
                    header_ranges=remote.headers,**report)


def get():
    r = requests.get(f"{SITE}/api/records/{RECORD}/files",timeout=(8,20))
    if not r.ok:
        raise OSError(f"public manifest responded with {r.status_code}")
    manifest = r.json()
    entries = {item["key"]:{k:item[k] for k in ("key","size","checksum")} for item in manifest["entries"]}
    files = {}
    for name in FILES:
        files[name] = metadata(name,entries[name])
        print(name,{k:v["shape"] for k,v in files[name]["dataset_fields"].items()},
              files[name]["header_bytes"],"header bytes",flush=True)
    result = dict(catalog=f"{SITE}/records/{RECORD}",manifest_sha256=sha(r.content),inspection_code_sha256=sha(Path(__file__).read_bytes()),publisher_files=entries,
                  readouts=files,velocity_array_elements_requested=0)
    (HERE/"caltech_metadata.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    get()
