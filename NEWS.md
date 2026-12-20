Unreleased
==========
- order 3: `k_order_solution!(g, f, moments, 3, ws)` computes the third derivatives of the decision
  rule, σ-terms included (g_yσσ, g_uσσ; optional third moments of the shocks in `moments[3]`), for a
  `KOrderWs` built with `order = 3`; tests against the exact solution of Burnside (1998) and the
  third-order equilibrium conditions of a small RBC model

0.1.2
=====
- fixing problems for models more complicated than Burnside

0.1.1
=====
- switch to FastLapackInterface v2.0.0

0.1.0
=====
- works for order = 2
- initial files
