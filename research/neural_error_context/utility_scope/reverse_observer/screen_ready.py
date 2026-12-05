"""Run the frozen overlap audit on published facility caches, without starting other transfers."""
import shutil
from pathlib import Path
import compare_hashes as audit

def main():
    available=[role for role in audit.ROLES if (audit.HERE/f'{role}_point.csv.gz').is_file() and (audit.HERE.parent/'cohorts/ntnu'/f'{role}_cache.json').is_file()]
    if not available:raise RuntimeError('No complete facility receipts available')
    audit.ROLES=available
    audit.run()
    if len(available)==1:
        for what in ('files','pairs'):
            src=audit.HERE/f'facility_overlap_{what}.csv'
            shutil.copyfile(src,audit.HERE/f'{available[0]}_firstpass_overlap_{what}.csv')
    print(available,flush=True)
if __name__=='__main__':main()
