"""Write a prospective split ledger from provider metadata, without opening velocity arrays."""

from pathlib import Path

import pandas as pd

from fit_phase import save
from issue_anchor import HERE
from kinematics_data import digest

OUT=HERE/"prospective_metadata"
RECORDS=[
    (240,567,16,"0bc8a660b3eba498222adae51046bc58"),
    (650,934,40,"68e5000aa830307a761372e41f0fcdee"),
    (910,481,56,"64ca1260c7d18ec01150f7571eb7ef61"),
    (1280,477,80,"b85adeafbcc488126f01c5199d87377a"),
    (1890,472,120,"3c2f99085be4e5995adc1d6e9360680b"),
    (2520,490,160,"929d12a30d93730d9aa88253c4e88b8c"),
]
DOI="10.22002/g2z1f-nex65"
ARCHIVE="https://data.caltech.edu/records/g2z1f-nex65"
METHODS="https://pmc.ncbi.nlm.nih.gov/articles/PMC13434176/"


def main():
    OUT.mkdir(exist_ok=True)
    regs=[]
    for reynolds,total,fps,checksum in RECORDS:
        segments=[int((k+.5)*total/12) for k in range(12)]
        assert len(set(segments))==12 and min(b-a for a,b in zip(segments,segments[1:]))>30
        for number in segments:
            for rate in (1,2):
                cut=40
                start=cut-19*rate
                end=cut+20*rate
                assert 0<=start<cut<end<100
                regs.append(dict(dataset=DOI,file=f"Re_{reynolds}.h5",provider_md5=checksum,
                                 acquisition=reynolds,segment=number,provider_segments=total,
                                 fps=fps,rate=rate,frame_dt_seconds=rate/fps,
                                 observed_from=start,observed_to=cut,target_to=end,step=rate))
    t=pd.DataFrame(regs)
    assert t.groupby(["file","segment","observed_to"]).rate.nunique().eq(2).all()
    t.to_csv(OUT/"candidate_windows.csv",index=False)
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"PROSPECTIVE_DATA.md"),acquisitions=6,
         proposed_windows=len(t),provider=ARCHIVE,methods=METHODS,metadata_recorded_only=True,
         data_license_metadata_unconfirmed=True,raw_bytes_acquired=0,candidate_frozen_for_this_set=False,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    main()
