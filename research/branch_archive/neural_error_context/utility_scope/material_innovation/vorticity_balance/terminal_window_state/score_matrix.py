"""Score the mixed or measured two-component coordinate comparisons."""

import argparse
import score_window


if __name__=="__main__":
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--role",choices=("mixed","measured"),default="mixed")
    opts.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    a=opts.parse_args()
    score_window.LABELS.update(matrix_physical="Physical units",matrix_scalar="Scalar local units",
                               matrix_full="Local two-component metric",matrix_wrong_axes="Spatially permuted axes")
    score_window.learned(a.role,a.seeds,"matrix_fit")
