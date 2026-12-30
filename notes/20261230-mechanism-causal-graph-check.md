> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Opus 5.6).

# Mechanism models checked against the causal graph, 30 December 2026

A new test, [`test_mechanism_causal_graph.py`](../tests/statistical_models/test_mechanism_causal_graph.py), builds each of the 53 mechanism models and reads the inputs that its outcome depends on. It then asks whether adjusting for those inputs is right under the [one-wave graph](../dag/dag-language-reading.dagitty). It fits nothing. No model, data file or stored fit was changed.

A pass means that the adjustment is right if the graph is right and general ability (`GA`) does not confound the effect. The mechanism models do not claim either. They still report adjusted associations.

## One-wave graph

| Result                                         | Models                                                                                       |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Pass                                           | 33                                                                                           |
| Pass, but the graph has no path to the outcome | 14, all letter sounds → receptive or expressive vocabulary, grammar or language fundamentals |
| Fail                                           | 6: `mech-061`, `063`, `072`, `161`, `163` and `172`                                          |

**The 14 with no path** are the negative controls. The graph says that letter sounds do not affect these outcomes, so any association must come from something else.

**The six that fail** have a moderator that letter sounds affect: blending (`PA`) in 061, 072, 161 and 172, and nonword reading (`NW`) in 063 and 163. Holding the moderator fixed removes the part of the effect that passes through it. It also links letter sounds to the moderator's other causes, which affect the outcome too. An example is `LS → PA ← TE → WR`. The docstrings of these models already say that the coefficient has the shape of a controlled direct effect without its identification, so nothing needs correcting. For blending, also adjusting for `TE`, `EV` and `RW` would close the measured paths. The test expects these six to fail and names the moderator responsible.

The models' own plans agree with the inputs of the built models in all 53 cases. The back-door function in [`test_lagged_dag_adjustment_sets.py`](../tests/test_lagged_dag_adjustment_sets.py) agrees that the back doors are closed in all 53. It does not look for variables that the exposure affects, so it cannot report the six failures.

## What the test does not check

- **The outcome's earlier score.** Every model adjusts for it, and the one-wave graph has no variable for it.
- **Measured ability** (`blocks` and `objass_c`). These are proxies for `GA`, not `GA` itself.
- **The period and child indexes.**
- **Whether a curve uses the right exposure.** A Gaussian-process curve holds its exposure in an unnamed array. The test confirms that there is exactly one such array and takes the exposure from the plan.

## Two-wave graph: a question for the authors

The [two-wave graph](../dag/dag-language-reading-lagged.dagitty) does have the outcome's earlier score. As a one-off check, each model was compared with it too, using the wave that the loader records for each covariate, both ages and the outcome's earlier score. The result is much less favourable. Leaving `GA` aside, only `mech-191` passes.

| What would close the open paths                           | Models                                                                                          |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Nothing more is needed                                    | 1: sessions → word reading                                                                      |
| The exposure's own earlier score                          | 28: every other word-reading model without a downstream moderator, and speech → nonword reading |
| The exposure's own earlier score and earlier word reading | 18: letter sounds → all other outcomes, and phonological memory → nonword reading               |
| Neither, because of the downstream moderator              | 6: the same six as above                                                                        |

For example, letter sounds and word reading at one wave share a cause in letter sounds at the wave before: `LS_t1 ← LS_t → NW_t → NW_t1 → WR_t1`. The models adjust for earlier word reading but not for earlier letter sounds.

This does not show that the reported associations are wrong. The graph covers one transition, while the models pool three transitions with different treatment histories. Adjusting for the exposure's earlier score would also change the question, from the level of a skill towards how much it changed, and would add a parameter to models of about 54 children. It does mean that passing the one-wave check is weaker evidence than it looks. The authors need to decide whether to fit companions that add the earlier score, or to state this as a limit of the mechanism family. No test covers the two-wave result.
