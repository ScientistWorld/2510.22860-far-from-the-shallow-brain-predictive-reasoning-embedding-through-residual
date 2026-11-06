# Far from the Shallow: Brain-Predictive Reasoning Embedding through Residual Disentanglement

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.22860"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.22860-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.22860](https://arxiv.org/abs/2510.22860) |
|:---|:---|
| **Domain** | Computational neuroscience / language-model interpretability |
| **TL;DR** | The paper separates lexical, syntactic, semantic, and reasoning information in LLM hidden states so deeper reasoning signals can be studied without shallow linguistic confounds. |

## Summary

The paper argues that full LLM hidden states are too entangled for clean brain-encoding analysis because shallow linguistic features dominate linear prediction. It identifies feature-specific layers using minimal-pair probes, then constructs residual embeddings by regressing lower-level layers out of higher-level layers. The resulting embeddings are validated by orthogonality and probing, then used to model ECoG responses during natural speech comprehension.

## Problem

Language-model hidden states mix several linguistic and cognitive signals. The problem is to separate representations associated with shallow linguistic processing from representations associated with deeper inference, then test whether those separated signals behave like distinct components rather than one entangled feature space.

## The paper's method

The paper introduces residual disentanglement for language-model hidden states. It localizes layers where syntax, meaning, and reasoning emerge, then removes lower-level layer information from higher-level layers with ridge regression to isolate feature-specific embeddings.

## Key results of the paper

- Qwen2.5-14B shows ordered feature saturation at syntax layer 6, meaning layer 20, and reasoning layer 30.
- Qwen3-1.7B, the scaled model used here, is reported with syntax layer 9, meaning layer 16, and reasoning layer 19.
- Residual embeddings reduce off-diagonal cosine overlap to at most 0.045, while raw hidden states can show much larger overlap.

## Run it

```bash
pip install sciworld
sw research 2510.22860 --mode innovate --agent claude-code
sw evaluate 2510.22860
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

