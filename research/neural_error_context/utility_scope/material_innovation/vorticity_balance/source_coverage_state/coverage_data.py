"""Shared file-stratified design for the coverage and direct-reference experiments."""
import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from prepare_coverage import HELD,ROOT,TRAIN,source_bank

PLAN=ROOT/"groups.json"
SEED=42


class Banks:
    def __init__(self):
        src=source_bank()
        self.panels={}
        for kind,roles in (("train",TRAIN),("held",HELD)):
            z=[src[r] for r in roles]
            rows=sum([q["rows"] for q in z],[])
            fields={k:torch.cat([q[k] for q in z]) for k in ("x","y")}
            refs={k:torch.cat([q["refs"][k] for q in z]) for k in z[0]["refs"]}
            self.panels[kind]=(pd.DataFrame(rows),fields,refs)
        a,b=(self.panels[k][0] for k in ("train","held"))
        assert not set(zip(a.domain,a.file))&set(zip(b.domain,b.file))
        self.plan(self.panels["train"][0])

    def plan(self,table):
        small={}
        for domain,d in table.groupby("domain"):
            original=d[["group","file"]].drop_duplicates().sort_values(["group","file"])
            assert original.file.nunique()==len(original)
            # Each four-file block contributes one representative, using only source identities.
            count=len(original)
            indices=np.floor(np.linspace(0,count-1,max(4,(count+3)//4))).astype(int)
            small[domain]=original.iloc[indices].file.tolist()
        self.groups=small
        all_={d:sorted(z.file.unique().tolist()) for d,z in table.groupby("domain")}
        info=dict(code=sha_file(__file__),source=sha_file(ROOT/"coverage_source.json"),seed=SEED,
                  levels={"narrow":small,"broad":all_})
        if PLAN.is_file():
            from run_innovations import read_json
            assert read_json(PLAN)==info
        else:
            write(PLAN,info)


class Orders:
    def __init__(self,rows,banks,scope,seed=42):
        self.rng=np.random.default_rng(seed)
        self.map={}
        for d,q in rows.groupby("domain"):
            if scope=="narrow":
                q=q[q.file.isin(banks.groups[d])]
            f={}
            for key,v in q.groupby("file"):
                if d=="source":
                    f[key]=v.index.to_numpy().reshape(-1,1)
                else:
                    endpoints=[]
                    for _,z in v.groupby("boundary"):
                        z=z.sort_values("rate")
                        assert z.rate.tolist()==[1,2]
                        endpoints.append(z.index.to_list())
                    f[key]=np.asarray(endpoints,dtype=np.int64)
            assert len(f)>=4
            self.map[d]=f
        self.numerical=sorted(set(self.map)-{"source"})
        assert len(self.numerical)==4

    def _file_draw(self,domain,count):
        a=self.map[domain]
        files=self.rng.choice(list(a),count,replace=False)
        return [a[k][self.rng.integers(len(a[k]))].tolist() for k in files]

    def draw(self):
        numeric=self.rng.choice(self.numerical,2,replace=False)
        result=self._file_draw("source",4)
        for d in numeric:
            result+=self._file_draw(d,1)
        return sum(result,[])
