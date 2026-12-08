from .evaluation import long
from reliability.backbone import configure

COMMON=("episode_current_cross","episode_complete_mask","episode_complete_shuffle","episode_plain")
POOLED=tuple("episode_pooled_"+x for x in ("current","prior","prior_mean","prior_scrambled"))

if __name__=="__main__":
    import sys
    configure()
    long(sys.argv[1],COMMON)
    long(sys.argv[1],POOLED,protocols=("lttta",))
