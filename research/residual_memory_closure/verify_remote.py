"""Check CL from a fresh bare object store, including a weight and raw physical scores."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],stderr=subprocess.PIPE,
                                   env={**os.environ,"GIT_TERMINAL_PROMPT":"0"})


def main():
    root=Path(__file__).resolve().parents[2];base="research/residual_memory_closure"
    out=root/".cache/memory_closure";out.mkdir(parents=True,exist_ok=True)
    commit=git(root,"rev-parse","HEAD").decode().strip()
    remote=git(root,"ls-remote","origin","refs/heads/CL").decode().split()[0]
    assert commit==remote,(commit,remote)
    url=git(root,"remote","get-url","origin").decode().strip()
    lock=json.loads((root/base/"results/lock.json").read_text());name=lock["allowed"]["unobserved"][0]
    required=["README.md","research/README.md"]+[base+"/"+p for p in ("REPORT.md","reproduce.sh",
             "results/primary.csv","results/lock.json","results/audit-final.json","results/decisions.csv",
             "results/models/"+name+".pt","results/legal/cylinder_unobserved_"+name+"_normal.npz")]
    with tempfile.TemporaryDirectory(dir=out) as repo:
        git(repo,"init","--bare","-q");git(repo,"remote","add","origin",url)
        git(repo,"config","remote.origin.promisor","true");git(repo,"config","remote.origin.partialclonefilter","blob:none")
        git(repo,"-c","protocol.version=2","fetch","--no-tags","--depth=1","--filter=blob:none","origin","refs/heads/CL:refs/remotes/origin/CL")
        assert git(repo,"rev-parse","refs/remotes/origin/CL").decode().strip()==commit
        paths=["README.md","research/README.md",base]
        listing=git(repo,"ls-tree","-r",commit,"--",*paths)
        assert listing==git(root,"ls-tree","-r",commit,"--",*paths)
        git(repo,"config","core.repositoryformatversion","1");git(repo,"config","extensions.partialClone","origin")
        verified={}
        for path in required:
            buf=git(repo,"show",commit+":"+path)
            assert buf==(root/path).read_bytes()
            verified[path]=hashlib.sha256(buf).hexdigest()
    receipt=dict(remote_head=remote,fresh_bare_head=commit,identical_tree_entries=len(listing.splitlines()),
                 tree_listing_sha256=hashlib.sha256(listing).hexdigest(),verified_blob_sha256=verified)
    (out/"remote-verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(remote,receipt["identical_tree_entries"],len(verified))
if __name__=="__main__":main()
