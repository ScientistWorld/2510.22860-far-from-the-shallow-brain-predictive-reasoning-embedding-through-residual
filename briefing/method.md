# Paper's Method

## Key Contribution

The paper introduces residual disentanglement for language-model hidden states. It first localises the layers where syntax, meaning and reasoning emerge. It then regresses lower-level layer information out of the higher-level layers with ridge regression, leaving feature-specific embeddings.

## Approach (Algorithm 1)

1. **Minimal-pair probing (Sec. 2.3).**
   - Every sentence of BLiMP (syntax), COMPS-BASE (meaning) and COMPS-WUGS-DIST (reasoning) is fed to the model in isolation, and the final-token hidden state of every layer is kept.
   - A logistic-regression classifier is trained per layer to tell acceptable from unacceptable sentences.
   - Each feature's saturation layer is the earliest layer after which no later layer improves accuracy by ε or more.
   - The layers come out in order, L_s < L_m < L_r.
2. **Residual embeddings (Sec. 2.4).**
   - E_l = H_0.
   - E_s = H_s − g_l(H_0), E_m = H_m − g_s(H_s), E_r = H_r − g_r(H_m).
   - Each g is a linear ridge regression with α chosen by 4-fold cross-validation. It is fit on every token of about 160k tokens from 16 *This American Life* episodes, with 50 tokens of context.
3. **Validation (Sec. 4).**
   - Sample-axis orthogonality.
   - Token-wise |cosine| among residuals of at most 0.045, against about 0.75 among hidden states.
   - Re-probing the residuals: each keeps its own task, and lower-level tasks drop on higher residuals by 33.8%, 36.8% and 19.4%.
4. **Brain encoding.** Ridge encoders from each embedding to Podcast-ECoG high-gamma responses.

## Reproduction in this workspace

`method/residual_disentanglement.py` implements steps 1–2 on Qwen3-1.7B in float32 and writes a `feature_map.npz` (layers and ridge maps).

**Probing**
- 1,000 pairs per task from the visible data.
- Per-sentence probes with grouped 4-fold CV.
- ε = 0.02. Each anchor is searched above the previous one.

**Ridge**
- Fit on a seed-dependent sample of 160k tokens of *This American Life* episodes. Episodes reserved for evaluation are excluded.
- 4-fold CV with α ∈ 10^-1..10^7.

**Selected layers:** 8/13/16 on 3 of 5 seeds; one seed picks 8/16/17, another 8/9/16. The paper's table gives 9/16/19 for this model.

Step 3 is done by the gym's evaluators on held-out inputs. Step 4, the ECoG encoding analysis, is not reproduced.
