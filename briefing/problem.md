# Problem Definition

## Research Question

Language-model hidden states mix several kinds of information: lexical identity, syntax, conceptual meaning and multi-step inference. The question is whether a frozen language model's hidden states can be turned into four feature spaces (lexicon, syntax, meaning, reasoning) that each carry their own kind of information while sharing as little as possible with the shallower ones.

## Why It Matters

Brain-encoding and behavioural analyses that use whole hidden states tend to be dominated by shallow lexical and syntactic signal. Features that isolate deeper, reasoning-related information, without lower-level confounds, let such analyses ask what the deeper information explains on its own.

## Setting

- The model is fixed: Qwen3-1.7B (28 transformer layers plus the embedding layer, hidden size 2048), run in float32.
- The lexicon feature is the embedding-layer state (layer 0).
- Each of syntax, meaning and reasoning is anchored at one transformer layer, ordered syntax < meaning < reasoning. Its feature is that layer's state with a linear function of the shallower anchors' states removed (see `briefing/evaluation.md` for the exact contract).
- Which layers to anchor at, and which linear maps to remove, are the open choices.

## Success Criteria

A good set of features does both of the following on inputs it never saw:

1. **Specificity.** A linear probe on a feature recognises the matching kind of linguistic contrast:
   - syntax: grammatical vs ungrammatical;
   - meaning: plausible vs implausible concept–property;
   - reasoning: a property inherited correctly through a novel word vs incorrectly.

   Probes for lower-level contrasts should do worse on the higher-level features.
2. **Separation.** On natural running speech, each feature is hard to predict linearly from the shallower layers, and the four features are nearly orthogonal token by token.

Improving one side by giving up the other does not count. Features that keep no information fail outright. Features that keep shallow information score badly on separation.
