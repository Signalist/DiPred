# Fixed reader budget and evaluation

Use a full-batch 240-step AdamW fit with width 24 then 12 and three reader seeds (42, 7, 109). Equal-weight the original files within each source domain. Normalize the physical loss with the prior registered source point risk of each domain. Fit feature means and scales on the source OOF table with the same file weights. The residual logit starts at the source-constant coefficient, clipped to [0.05, 0.95] for optimization only.

The magnitude control uses absolute aligned cosines so its parameter count and representation of aligned magnitude match the signed reader. The displaced control uses the signed cosines of a spatially rolled observed-error packet. All models share the issued predictions, and all common energy inputs are unchanged. Reader and point-model seeds are paired in held replay. Use the one source OOF point-model seed fixed in the crossfit definition. No held data determine any fit or model choice.
