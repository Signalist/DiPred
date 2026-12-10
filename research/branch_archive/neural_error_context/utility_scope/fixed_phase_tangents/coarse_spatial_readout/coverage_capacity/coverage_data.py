"""Keep group and physical-content exclusions outside both training pools."""

from contextlib import suppress

import numpy as np
import pandas as pd
import torch

from acquire import fingerprint
from field_data import archive, development, fixed_space, target_free
from innovation_packets import numeric_inputs, numeric_targets


def frame_hash(observed,truth):
    return [frozenset(fingerprint(q) for q in torch.cat((x,y),dim=1).unbind(1))
            for x,y in zip(observed.cpu(),truth.cpu())]


def open_pools(helper):
    old,raw,old_id=archive("fit")
    content=frame_hash(raw["x"],raw["y"])
    assert [fingerprint(x) for x in raw["x"]]==old.x_sha.tolist()
    assert [fingerprint(y) for y in raw["y"]]==old.y_sha.tolist()
    current=dict(development(helper))["strong"]
    issued,m,_=numeric_inputs()
    target,_=numeric_targets()
    assert m[["file","origin","rate","boundary"]].equals(current["meta"][["file","origin","rate","boundary"]])
    new_content=frame_hash(issued["x"],target["y"])
    assert not set(old.file)&set(m.file)
    return old,raw,old_id,content,current,new_content


def filtered(matrix,content,held_group,blocked):
    same=matrix.group.eq(held_group).to_numpy()
    exact=np.array([not x.isdisjoint(blocked) for x in content])
    return np.flatnonzero(~same & ~exact),dict(group=int(same.sum()),frame=int((~same & exact).sum()))


def profiles(p,index):
    return dict(query=p["query"]["empty_recurrent"][index],base=p["center"][index],
                scale=p["scale"][index],target=p["truth"][index])


@torch.no_grad()
def make_fold(pools,helper,held_group):
    old,raw,old_id,old_content,curr,current_content=pools
    meta=curr["meta"]
    held=np.flatnonzero(meta.group.eq(held_group).to_numpy())
    forbidden=set.union(*(set(current_content[i]) for i in held))
    cur,cur_removed=filtered(meta,current_content,held_group,forbidden)
    accepted_current=set.union(*(set(current_content[i]) for i in cur))
    past,old_removed=filtered(old,old_content,held_group,forbidden | accepted_current)
    current_rows=meta.iloc[cur].reset_index(drop=True)
    old_rows=old.iloc[past].reset_index(drop=True)
    assert not set(current_rows.file)&set(meta.file.iloc[held])
    assert int(held_group) not in set(current_rows.group) | set(old_rows.group)
    assert old_rows.group.nunique()>1 and current_rows.group.nunique()>1
    assert set(old_rows.rate)==set(current_rows.rate)=={1,2}
    assert all(x.isdisjoint(forbidden) for x in [*(current_content[i] for i in cur),
                                                 *(old_content[i] for i in past)])

    x,n,h,mid,y=(raw[k][past].cuda() for k in ("x","native","history_endpoint","midpoint","y"))
    old_base=fixed_space(x,mid,old_rows,"midpoint",native=n,truth=y)
    rr=torch.as_tensor(old_rows.rate.to_numpy(),device=x.device)
    old_data=target_free(x,n,h,old_base,h,rr,helper)
    old_data["truth"]=y
    p=profiles(old_data,slice(None))
    q=profiles(curr,cur)
    v=profiles(curr,held)
    for name in ("base","target","scale","query"):
        assert p[name].shape[1:]==q[name].shape[1:]==v[name].shape[1:]
    joined={key:torch.cat((q[key],p[key]),dim=0) for key in q}
    cols=["group","file","origin","rate","boundary"]
    ledger=pd.concat((current_rows[cols].assign(pool="current",source_row=cur),
                      old_rows[cols].assign(pool="old",source_row=past)),ignore_index=True)
    ledger=ledger.assign(training_row=np.arange(len(ledger)))
    data=dict(current=q,old=p,mixed=joined)
    used=dict(current=cur,old=past,held=held)
    info=dict(held_group=int(held_group),current_removals=cur_removed,old_removals=old_removed,
              current_files=current_rows.file.nunique(),old_files=old_rows.file.nunique(),
              current_groups=sorted(map(int,current_rows.group.unique())),
              old_groups=sorted(map(int,old_rows.group.unique())),
              old_cache=old_id,current_cache=curr["hash"],exact_shared_training_eval_frames=0)
    return data,v,ledger,meta.iloc[held][cols],used,info
