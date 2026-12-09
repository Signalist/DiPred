from .lock import verify
from .score import run

if __name__=="__main__":
    lock=verify()
    for r in lock["historic_panels"]:
        for t,allowed in lock["allowed"].items():
            for n in allowed:run(r,t,n,int(n.rsplit("-",2)[1]))

