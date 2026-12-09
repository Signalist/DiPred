# Invalid first attempt

The standalone issue check found a channel-grouping mistake in ablation preprocessing. The packing groups the channels by Haar band, with all six fields per band. This attempt used field-contiguous slices. It removed or retained the wrong signals and its scores do not measure Native attribution. Retain the original code, receipt, score tables and failure log. Final attribution is based on the corrected run in the parent results directory.
