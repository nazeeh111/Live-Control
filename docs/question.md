# Study question and acceptance criteria

Can a model-free training controller use live learner statistics to choose better interventions, including doing nothing, on task families absent from development? Compare progressively richer, equally resourced controllers with competitive recipes, tuned schedules, a simple adaptive rule and an adaptive optimizer.

* Measure immediate and lasting effects against matched unchanged continuations from complete checkpoints collected during learning, plateaus and instability. Replicate all actions, fit on pre-action inputs, include controller-induced states during development, keep lineages together, and evaluate decisions on new branches.
* Use pilots before testing to choose normalization and the independent run count. Freeze models and test rules first. Measure independent normalized final return, sustained losses, lower tails, and time to targets including failures. Apply common deployment ceilings. Account for workers, probes, overhead, development break-even, uncertainty and the cheapest information level within a preset noninferiority margin.
* As a diagnostic only, reproduce each live schedule on its own seed before assigning schedules randomly with no fixed points within task, recipe and budget. Account for donor dependence.
* Release the evidence, executable controller, replayable checkpoint benchmark, schedules, assignments, traces, figure commands and a source-bundled, visually checked research paper, including negative results.
