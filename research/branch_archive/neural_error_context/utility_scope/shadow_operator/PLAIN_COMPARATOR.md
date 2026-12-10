# Frozen ordinary source competitor

The ordinary supervised neural head never uses retrospective support fields in inference. Its profile receives the observed X and the already-issued frozen native field b. A full-window FixedHistory(42) predictor uses X alone. The common v argument is accepted and ignored.

From the repository root run the following shell setup.

~~~bash
source research/neural_error_context/utility_scope/shadow_operator/env.sh
~~~

~~~python
from plain_comparator import PlainComparator
model = PlainComparator()
pred = model.from_fields(x, b, v)
~~~

Inputs and outputs are physical float32 CUDA tensors [B,2,20,32,64]. If an evaluator already holds the exact full-window output of the released FixedHistory(42), it can instead call model.from_history(x,b,history). The two batch entry points make zero new native calls. Standalone model.predict(x) issues the single native trajectory needed for b.

The source-only checkpoint chosen at step 900 is strong/no_update_42_900.pt, SHA256 3ce0aa296ded87e311bc3bc5980ea51cc7a85bcf66d4de437ebf665edb548f96. The complete selection and immutable dependency identifiers are in strong/ordinary_comparator.json, strong/source_selection_identity.json and the existing seven-field source identity. The comparator loads the source-frozen 1200-step history-only affine field and signed extension from utility_scope/fixed_history, plus their upstream X-only history predictors. Frozen FFORMA6 and the 8/12-cut supports are not evaluated for this baseline. The validation MSEs multiplied by 10⁶ were 138.59 on the original source and 1328.79 on numerical source, equal-side 733.69. Endpoint minima do not establish convergence.
