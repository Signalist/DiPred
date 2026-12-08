"""Separate routing errors from residual-expert errors on the opened old facility."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from conditioned_model import describe, prepare
from fine_query import design
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_predictor_span import project
from issue_conditioned import ContextIssuer, ROOT
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP
from train_prefix import configure


@torch.inference_mode()
def legal_inputs(raw, archive, engine):
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h = torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    c = torch.cat([reference_batch(xx,2,bb,hh,uu,[engine.pure])[0][:,0]
                   for xx,bb,hh,uu in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    packet = tuple(archive[k].to(x) for k in ("clean","hidden"))
    panel = engine.bind(x,2,(b,h,c),pd.DataFrame(raw["rows"]).assign(rate=2))
    return engine.prepare_fields(panel,packet)


@torch.inference_mode()
def actions(raw, source, identity, tag, out):
    engine = ContextIssuer(0,("expert_aligned",))
    data = legal_inputs(raw,source,engine)
    standard = tuple(data.past.new_tensor(engine.standard[k]) for k in ("center","scale"))
    item = prepare(design(data)["fine_actual"],describe(data.past,data.sound,data.movement),standard)
    model = engine.context_heads["expert_aligned"]
    gain_ = 1.5*(5*model.gains).tanh()
    windows = []
    for i in torch.arange(len(item),device=item.normalized.device).split(8):
        q,s,r,v,d = item.fine.reading(i,0,"pooled_free")
        native = item.fine.native[i]-item.fine.centers[i,1]
        a,b = [prune(q,s,r,v,d,"pooled_free")[1] for prune in model.experts]
        measured = project(a*gain_[0],d,native)
        numerical = project(b*gain_[1],d,native)
        g = model.mixer(item.context(i,"conditioned")).sigmoid()
        mix = g[:,None,:,None,None]
        result = v+mix*measured+(1-mix)*numerical
        windows.append([z.cpu()/VELOCITY_RATIO for z in (v,measured,numerical,result)]+[g.cpu()])
    v,m,n,p,g = (torch.cat(z) for z in zip(*windows))
    prior = read_json(ROOT/"facility"/"poitiers"/"issue.json")
    cache = CACHE/prior["forecast_cache"]
    assert sha_file(cache) == prior["tensor"] and identity == prior["source"]
    cached = torch.load(cache,map_location="cpu",weights_only=True)["expert_aligned"]
    torch.testing.assert_close(p,cached,atol=2e-6,rtol=1e-5)
    frozen = dict(anchor=v,measured_delta=m,numerical_delta=n,issued=p,gate=g)
    file = CACHE/f"{tag}-expert-routing-42.pt"
    temporary = file.with_suffix(".partial")
    torch.save(frozen,temporary)
    temporary.replace(file)
    write(out/"issue.json",dict(code=sha_file(__file__),source=identity,fitted=engine.forecast_weights,
                                cache=file.name,tensor=sha_file(file),future_labels_read=0,
                                paired_issue=sha_file(ROOT/"facility"/"poitiers"/"issue.json")))
    return frozen


def run():
    observed,tag,identity = get_observed()
    assert (HIDDEN/"capture.json").is_file()
    fields = capture(observed,tag,identity)
    out = ROOT/"facility"/"routing"
    out.mkdir(exist_ok=True,parents=True)
    audit = actions(observed,fields,identity,tag,out)
    target = ARCHIVE/"target.json"
    proof = read_json(target)
    labels = CACHE/f"{tag}-labels.pt"
    assert sha_file(labels)==proof["labels"] and proof["issue"]==identity
    assert not any(r["excluded_content"] for r in proof["target_ledger"])
    y = torch.load(labels,map_location="cpu",weights_only=True)
    panel = SimpleNamespace(rows=observed["rows"],target=y["y"],mask=y["mask"])
    v, m, n, p, g = [audit[name] for name in ("anchor","measured_delta","numerical_delta","issued","gate")]
    d = m-n
    first = v+n
    mask = y["mask"][:,None]
    masked_error = torch.where(mask,y["y"]-first,0)
    masked_direction = torch.where(mask,d,0)
    num = (masked_error*masked_direction).sum((1,2,3,4))
    den = masked_direction.square().sum((1,2,3,4))
    oracle = (num/den.clamp_min(1e-14)).clamp(0,1)
    fields = dict(frozen=v, learned_gate=p, measured_branch=v+m, numerical_branch=v+n,
                  equal_weight=v+.5*(m+n), truth_assisted_weight=first+oracle[:,None,None,None,None]*d)
    scores = [dict(r,scope="poitiers_previously_used") for arm,field in fields.items()
              for r in records(panel,field,"poitiers_measured",arm,0,42)]
    data = with_columns(pd.DataFrame(scores))
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    values = pd.DataFrame(g.numpy(),columns=[f"lead_{j}" for j in range(1,21)])
    weights = pd.concat((pd.DataFrame(observed["rows"])[["file","group","origin"]],values),axis=1)
    weights.assign(truth_assisted_window_weight=oracle.numpy()).to_csv(out/"gates.csv",index=False)
    table = []
    for metric in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
        matched = data.groupby(["group","file","arm"])[metric].mean().unstack()
        for name in fields:
            if name != "frozen":
                table.append(dict(arm=name,metric=metric,**boot(matched[[name,"frozen"]],gain)))
    paired = pd.DataFrame(table)
    paired.to_csv(out/"paired.csv",index=False)
    save_receipt(out,"receipt.json",source=sha_file(target),code=sha_file(__file__),truth_assisted=True,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(paired.query("metric=='mse'").round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
