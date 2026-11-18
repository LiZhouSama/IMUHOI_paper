# Experiment design and narration

Use this guide to organize existing results or, when asked, to plan experiments. It is not a demand for more benchmarks, seeds, or runs.

## Start from the question, not the available metric

Identify the central claim and the observation that distinguishes it from a plausible alternative. Then choose the closest available comparison. An experiment should teach something even if the proposed method does not win.

| Question | Informative comparison | What the prose must make clear |
| --- | --- | --- |
| Does the method improve the task? | Method and baselines under one protocol | Data, split, protocol, metric, checkpoint rule |
| What contributes to the gain? | Remove or replace one component and retrain | What the variant removes and what stays fixed |
| Does accuracy hold over time? | Error versus sequence length or time since the start | Online or offline, how the state is initialized, sequence lengths |
| Does an upstream estimate matter downstream? | Oracle or perturbed input to a frozen downstream module | Which input is replaced, and by what |
| Does the method transfer? | Train on one dataset, test on another without retraining | Differences in subjects, objects, sensors, and labels |
| What does efficiency mean here? | Per-frame latency and throughput on stated hardware | Whole pipeline or one module, batch size, lookahead latency |
| What fails, and why? | Cases, subgroups (for example interaction modes), targeted probes | How cases were selected; observation versus explanation |

These are alternatives, not seven mandatory experiments. Use the evidence needed for this paper's main claim.

## Three evidence structures

### Diagnose a bottleneck, then target it

A measurement makes the intervention worth trying: error growth concentrated in one phase of an interaction motivates a mechanism for that phase, and the later comparison asks whether the mechanism helps there. A retrospective explanatory order is fine; an invented chronology is not.

### Follow a repair through the pipeline

In a multi-stage system, show the upstream change, its effect on the intermediate estimate, and its effect on the final output. Intermediate diagnostics and task metrics answer different questions. Do not present each improvement as causally isolated unless the comparison isolates it.

### Establish the main result, then explain behavior

Lead with the main comparison when the mechanism is intuitive, then examine components, behavior over time, subgroups, and failures. Do not move all explanatory evidence to the appendix just because the main table looks strong.

## Protocol facts readers need (inertial motion capture and HOI)

- Online (causal, fixed lookahead) or offline operation, and the latency implied by the lookahead.
- What the method receives at initialization (for example a ground-truth initial pose or object state), and whether every baseline receives the same.
- Sensor noise: real recordings, or the simulated noise model, and whether training and testing share it.
- Evaluation units: full sequences or fixed windows, and their lengths.
- How each baseline was obtained: retrained under the same protocol and data, official checkpoints, or numbers reported in its paper.
- Checkpoint selection: a validation split, a fixed training budget, or the final checkpoint.
- The number of training seeds, and whether a reported difference exceeds the seed spread.

State these once in the setup. Repeat a condition next to a number only where it changes how that number is read.

## Choose controls that answer the actual question

For an ablation, identify the changed variable and the information still available. Removing a cue differs from keeping it while changing where it enters. Retraining without a component differs from disabling it at test time. A published score under another protocol is context, not a matched comparison.

Preserve metric meaning. Define each metric once, with units and the frames it covers (all frames, contact frames, a window around transitions). Do not invent uncertainty estimates or call an untested difference significant.

## Use existing evidence before proposing more

For a revision, map the current evidence to the questions above. A needed comparison may already exist in the experiment records or in an appendix table; improve its placement or explanation before asking for another run.

If experiment planning is requested, prioritize the smallest comparison that could change the central conclusion. Explain which competing interpretation it distinguishes and what each outcome would teach. A concrete suspected error needs truthful handling; a hypothetical concern should not become an endless experiment queue.

## Describe the finding in the right order

Give the overall pattern, a representative comparison or exception, then the implication. Use subgroups to show where the gain appears. Keep a near tie visible without repeated caveats. Treat an unexpected or mixed result as a finding rather than an editorial problem.

A case study shows the relevant input, the output, the method's response, and the consequence. Keep selected cases distinct from population statistics. A failure analysis explains how an observed failure propagates rather than listing everything that could go wrong.
