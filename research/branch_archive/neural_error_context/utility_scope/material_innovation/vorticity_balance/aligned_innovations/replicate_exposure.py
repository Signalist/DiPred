"""Apply the same predeclared fit-base exposure probe to the remaining matched seeds."""

import argparse

from fit_exposure import main


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seed",type=int,choices=(7,109))
    main(cli.parse_args().seed)
