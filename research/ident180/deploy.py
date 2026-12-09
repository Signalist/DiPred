"""Open the single method approved by the preregistered development and confirmation gates."""
from .predict import Predictor as Experiment
from .common import HERE, RESULTS, REF, load, digest, save, pd

def decide():
    lock=load(HERE/'protocol/seal.json');decision={}
    for task,candidate in lock['primary'].items():
        row=pd.read_csv(RESULTS/'outer'/task/'summary.csv').set_index('arm').loc[candidate]
        promoted=candidate!=REF[task] and bool(row.passed)
        decision[task]=dict(arm=candidate if promoted else REF[task],development_candidate=candidate,
            confirmed_promotion=promoted,J=float(row.J),worst=float(row.worst),absolute_ratio=float(row.absolute_ratio),tail_ratio=float(row.tail_ratio))
    save(RESULTS/'deployment.json',dict(seal=digest(HERE/'protocol/seal.json'),tasks=decision))
class Predictor(Experiment):
    def __init__(self,task,seed=42):
        manifest=load(RESULTS/'deployment.json')
        if manifest['seal']!=digest(HERE/'protocol/seal.json'):raise ValueError('deployment manifest seal mismatch')
        super().__init__(task,seed,manifest['tasks'][task]['arm'])
if __name__=='__main__':decide()
