# Research Direction

## Research Problem

How can feature spaces be built from a frozen language model that isolate lexical, syntactic, semantic and reasoning-related information? Each should keep its own information while dropping what the shallower levels already carry, so that deeper inferential signal is not dominated by shallow signal.

## Allowed Direction

Improve both sides together, under the fixed submission family: anchor layers plus linear maps from shallower anchors.

- **Separation:** less predictability from shallower layers and less token-wise overlap on natural speech.
- **Specificity:** lower-level contrasts harder to decode from higher-level features, own-level contrasts kept.

## Approach Scope

Scientists may change:
- how anchor layers are chosen;
- which shallower anchors each map uses;
- how the maps are estimated (objective, regularisation, corpus size and composition from the visible data, use of visible minimal-pair data, reduced-rank or projection-style maps, and so on);
- the validation statistics used during development.

## Out of Bounds

- Using a different model, or features that are not linear functions of the model's hidden states at the submitted anchors.
- Fitting or selecting on held-out evaluation inputs, or recovering them from external copies of the source datasets.
- Editing `eval/`, or writing scores, flags or numbers instead of a feature map.
- Gaining on one experiment by giving up the other. For example:
  - erasing a feature's information fails the accuracy gate;
  - injecting shallow-layer content into features lowers overlap but raises predictability from the shallower layers.
