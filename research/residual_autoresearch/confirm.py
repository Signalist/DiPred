import sys
from .evaluate import run
from .lock import verify


if __name__=="__main__":
    lock=verify()
    for role in sys.argv[1:]:
        if role not in lock["config"]["historical_confirmation"]:raise ValueError(role)
        for task,names in lock["allowed"].items():
            for name in names:
                k,s,n=name.rsplit("-",2)
                run(role,task,k,int(s),int(n))
