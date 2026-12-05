"""Score the wider expert competitors after both source weights are fixed."""
import pandas as pd
from fit_mixed import bundle, todev
from io_mixed import device, get, HERE, torch, TRANSFER
from issue_mixed import restore_mixed
from physical_metrics import rows as metrics
from aggregate import pair


@torch.inference_mode()
def main():
    device()
    nets = {a: restore_mixed('mixed_' + a + '_42_1500', 'library_freeze.json')
            for a in ('tenblend', 'tenfield')}
    nets['signed'] = restore_mixed('mixed_signed_42_1500', 'three_seed_freeze.json')
    outcomes = []
    for r in ('source_selection','sim_validation','confirm','reserve','foil','settings','paired'):
        inp = get(r)
        arrays = todev(inp)
        for i in range(0, len(inp['rows']), 5):
            sl = slice(i, i + 5)
            x, q, h, e, s, y = bundle(arrays, sl)
            meta = [dict(**row, role=r) for row in inp['rows'][sl]]
            for tag, net in nets.items():
                pred = net(x, q, h, e, s)
                outcomes.extend(metrics(meta, tag, pred, y, s))
    data = pd.DataFrame(outcomes)
    line = pd.read_csv(TRANSFER/'field_file_lineage.csv').rename(columns={'phase':'role','split':'domain'})
    data = data.merge(line[['role','domain','file','unique_content_in_sequence']],
                      on=['role','domain','file'], how='left', validate='many_to_one')
    data['unique_content_in_sequence'] = data.unique_content_in_sequence.fillna(True)
    data.to_csv(HERE/'wider_library_leads.csv.gz', index=False)
    file_risk = data[data.unique_content_in_sequence].groupby(['role','domain','arm','file']).mse.mean()
    summary = []
    for (role, domain), chunk in file_risk.reset_index().groupby(['role','domain']):
        risk = chunk.pivot(index='file',columns='arm',values='mse')
        for model, ref in [('signed','tenblend'),('tenfield','tenblend'),('signed','tenfield')]:
            summary.append(dict(role=role,domain=domain,model=model,ref=ref,**pair(risk[model],risk[ref])))
    pd.DataFrame(summary).to_csv(HERE/'wider_library_comparisons.csv', index=False)


if __name__ == '__main__':
    main()
