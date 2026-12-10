# Check the information carried by implied noise on the deterministic issue

The frozen DiPred issues one deterministic trajectory from zero, with four network outputs that estimate clean fields. At consecutive scheduler levels its implied noise is reconstructed from the current noisy state and the network clean estimate. In the implemented deterministic update, the change between two consecutive implied noise fields is exactly the clean-estimate difference multiplied by the next level's square-root signal-to-noise ratio.

The audit records both inputs and outputs of the four existing denoising calls on frozen registered observations. It checks this identity and the scheduler transition against actual network inputs, not against a second generated trajectory. This decides whether raw noise differences offer independent features beyond the same four clean stage outputs. Further study of network features or jointly predicted physical residuals requires a different representation.
