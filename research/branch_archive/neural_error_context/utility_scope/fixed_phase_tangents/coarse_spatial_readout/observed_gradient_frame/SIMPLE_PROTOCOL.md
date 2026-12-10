# Same-source SimpleRes refit

The SimpleRes comparison refits the original four-channel three-layer convolution and a width-12 capacity control on the same four-window optimizer draws and full-window physical MSE. Use the frozen input normalization and a fixed physical output scale from the source Native residual. Retain 128 and 384 as matched budgets and include 768 to check whether the comparison is sensitive to SimpleRes training length. Both versions use the same once-issued Native result without a second backbone call. The original architecture lives in the sibling `DiPred-residual-20to20` working tree.

Repeat the unchanged optimizer and data draws to 2,000 updates because both SimpleRes arms still improved at 768. Keep this as a training-length sensitivity analysis. Verify exact replay of the earlier budgets before interpreting the extended result. Keep the matching-budget and extended-budget tables distinct.
