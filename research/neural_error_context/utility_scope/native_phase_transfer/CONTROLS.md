# Check backbone dependence and separate mean-field improvement

Train the exact same readout using only the observed window, the strict-history forecast and its observed short-prediction error context. Replace both the add-back point and every forecast argument with strict history. Keep the original sample schedule, optimizer, parameter count, source MSE units and checkpoints. This is a standalone history competitor. Its final prediction and feature generation require zero backbone denoises.

Separately, evaluate the exact aligned weights with the three previously registered control inputs. Preserve the common frozen source-selected point. Separate the actual aligned correction into its temporal mean and zero-mean part and evaluate each as a retrospective attribution. Fixed-weight perturbation measures dependence. Compare these data with the independently retrained controls and the full legal history competitor before attributing whole-window improvement.
