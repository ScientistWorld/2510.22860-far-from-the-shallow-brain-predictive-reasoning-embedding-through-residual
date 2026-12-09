# Experiment Overview

Both experiments score the same submission: four feature spaces (lexicon, syntax, meaning, reasoning) derived from a frozen Qwen3-1.7B. The evaluator rebuilds them on inputs that methods never see. Every number is computed by the evaluator. A run that breaks the submission contract, or keeps too little of its own information, gets the worst value of every metric.

## residual_orthogonality

Do the features stop repeating shallower information?

The test uses held-out natural running speech (an ECoG podcast transcript and unseen episodes of a radio programme). It measures:
- how much of each feature can still be predicted linearly from the shallower layers it is meant to exclude;
- how much the four features overlap token by token.

Raw hidden states score very badly here. A method cannot do well by injecting shallow content, which lowers overlap but raises predictability.

## residual_probe_specificity

Does each feature keep the information it is named for, and lose the lower-level information it is meant to exclude?

Probes are trained per sentence on held-out minimal pairs: unseen grammar paradigms, unseen concept properties, and unseen nonce words. It asks two things:
- **Keeping:** each feature should support its own contrast. This is the constraint side, and a minimum accuracy is required.
- **Losing:** lower-level contrasts should be harder to decode from higher-level features. This is the benefit side.

Making the orthogonality metrics look good by erasing information fails here.
