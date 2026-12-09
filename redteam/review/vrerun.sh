#!/bin/bash
# Review reruns, one GPU each, from copies of the final code without the evaluator caches
# (Qwen3-1.7B and the visible corpora bound read-only; the evaluators rebuild their hidden-state caches).
cd /home/user
# copy 1: the hidden test on the 5 stored reference seeds
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: the reference at a new seed, 144, and the review probe, fixed layers 4/10/22 instead of the
# saturation-based layer search (seed 13)
M="python method/residual_disentanglement.py --model-path data/downloads/Qwen3-1.7B --probe-pairs-per-task 1000 --corpus-tokens 160000 --epsilon 0.02"
$M --seed 144 --output-dir vck/vref_seed144
$M --seed 13 --layers 4,10,22 --output-dir vck/vprobe_layers_4_10_22
python eval/test/evaluate.py --checkpoints vck --output redteam/review/vvariants_test.json
# copy 2 (seed 13 removed): seed 13 from scratch, then the hidden test on the 5 seeds
SEED=13 bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
