"""Count executed decoder batches on a representative update; no held targets."""
import torch
from ..dy_residual.train import parameters, training_loss
from .common import OUT, PRIOR, RELEASE, SCHEDULE, SEEDS, cache, read_json, setup, source, write
from .train import ARMS, objective
from .score import joint_eligible


def main():
    setup()
    values,_ = cache('fit')
    rows=[]
    for seed in SEEDS:
        model,mu,sd=source(seed,'stage-B')
        data=((values[0][:2]-mu)/sd,(values[1][:2]-mu)/sd,(values[2][:2]-values[1][:2])/sd)
        receipt=read_json(RELEASE/'formal'/str(seed)/'fit.json')
        for arm in ['B-final',*ARMS]+(['B-each-joint','B-final-joint'] if joint_eligible() else []):
            model.interpolator.requires_grad_('joint' in arm)
            counts={'I':0,'F':0,'I_fields':0}
            def count_i(layer, inputs, output):
                counts['I']+=1
                counts['I_fields']+=len(output)//2
            def count_f(layer, inputs, output):
                counts['F']+=1
            hi=model.interpolator.head.register_forward_hook(count_i)
            hf=model.forecaster.head.register_forward_hook(count_f)
            try:
                if arm.startswith('B-final'):
                    loss=training_loss(model,'path',*data,None,SCHEDULE)
                    key='DY-path-joint' if arm.endswith('joint') else 'DY-path-frozen-I'
                    previous=receipt['methods'][key]
                    seconds=sum(x['seconds'] for x in previous['candidates'])
                    windows=sum(x['windows_seen'] for x in previous['candidates'])
                else:
                    loss,_=objective(model,arm,*data)
                    own=read_json(OUT/'formal'/str(seed)/(arm+'.json'))
                    seconds,windows=own['seconds'],own['windows']
                loss.backward()
                model.zero_grad(set_to_none=True)
            finally:
                hi.remove()
                hf.remove()
            rows.append(dict(seed=seed,method=arm,steps=600,windows=windows,
                             continuation_seconds=seconds,stage_A_seconds=receipt['stage_A']['seconds'],
                             stage_B_seconds=receipt['stage_B']['seconds'],parameters=parameters(model),
                             trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                             f_batches_per_update=counts['F'],i_batches_per_update=counts['I'],
                             learned_i_leads_per_update=counts['I_fields'],
                             f_batches_at_600=600*counts['F'],i_batches_at_600=600*counts['I']))
    screening=[]
    for seed in [42]:
        pilot=read_json(RELEASE/'pilot'/str(seed)/'fit.json')
        for method in ARMS:
            own=read_json(OUT/'pilot'/str(seed)/(method+'.json'))
            screening.append(dict(seed=seed, method=method, updates=80, physical_mse=own['validation']))
        for method in ('DY-path-frozen-I','IF-single','DY-path-joint','SimpleRes'):
            score=pilot['methods'][method]['candidates'][0]['validation_mse20']
            screening.append(dict(seed=seed,method=method,updates=80,physical_mse=score))
    write('pilot_validation.csv',screening)
    write('training_cost.csv',rows)


if __name__=='__main__':
    main()
