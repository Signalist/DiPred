# Freeze correction weights for two existing development domains

Replay the point and all matched controls on every registered old shear-flow and controlled-cylinder origin. The inputs, strong point and head parameters are exactly the ones specified in the source fit. The normalization is determined from each observed velocity window, using the same formula across all domains. Retain actual physical cadence and keep panel means separate. No hyperparameter, stopping decision or correction weight is chosen using these two cohorts. They are pre-existing development data.

Use the 480-step checkpoints from seeds 42, 7 and 109 and report separately fitted models as well as file-paired averages over the seeds. The arithmetic point ensemble is not used. Compare frozen ridge, Native, SimpleRes, prior strong point, strict history and all matched controls under the same one-trajectory direct issue. Preserve every retained trajectory and its original-file grouping.
