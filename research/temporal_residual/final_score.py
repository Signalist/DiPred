"""Execute each locked arm once on the held foil files, then the transfer panel."""
from .data import CACHE,OUT,prepare,sha,read
from .evaluation import short,long
from .external import run
from .lock import verify


def main():
    lock=verify()
    path=CACHE/"test.pt"
    if not path.exists() or not (OUT/"source-test.json").exists():
        prepare("test")
    assert sha(path)==read(OUT/"source-test.json")["cache"]
    short("test",lock["final"]["short"])
    for protocol in ("unobserved","lttta"):
        long("test",lock["final"][protocol],protocols=(protocol,))
    run()


if __name__=="__main__": main()
