"""Two default deployments using only the repository example and restored checkpoints."""
from .deploy import Predictor
from .common import ROOT, sha, np

def run():
    folder=ROOT/'research/output_calibration/results/example'
    with np.load(folder/'conditions.npz') as condition:
        initial=condition['H'];previous,issued=map(float,condition['clock'][0])
    dt=(issued-previous)/200;first_time=issued-19*dt
    with np.load(folder/'reveal.npz') as revealed:truth=revealed['Y']
    for task in 'AB':
        stream=Predictor(task);stream.reset(initial,dt,first_time);hashes=[]
        for k in range(9):
            b,z=stream.predict_block();assert b.shape==z.shape==initial.shape
            assert np.isfinite(z).all();hashes.append(sha(z.tobytes()))
            if task=='B':stream.reveal(truth[:,k],last_frame=40+k*20,observed_through=first_time+(39+k*20)*dt)
        state=stream.state();assert state['issued']==9 and not state['reveal_pending']
        stream.reset(initial,dt,first_time);assert sha(stream.predict_block()[1].tobytes())==hashes[0]
        print(task,stream.arm,hashes[0],hashes[-1])
if __name__=='__main__':run()
