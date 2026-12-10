# Dissolve — Phase A probes (ChatGPT contract v6)

Read-only GPU checks on the step-13456 base model. 0 training, 0 SWITCHes.

Open in Colab:
https://colab.research.google.com/github/mrfucker-lab/dissolve-phaseA/blob/main/dissolve_phaseA_colab_v6.ipynb

- P-A1a successor generation (bar 90/100)
- P-A1b successor verification (bar 90/100)
- P-A2 first-equation likelihood, verbalized operators (bars: mean Δ ≥ +0.50
  nats/token, ≥ 70/100 positive, 95% bootstrap CI lower > 0, G ≥ −0.20)

If ANY bar fails, the program stops with SWITCH 3 unspent — no training,
no retry of this idea. If ALL pass, Phase B is a separate notebook
(25 steps, blocks 24–27 only, 28–31 frozen, LR 2e-6).
