"""The generic passes and what holds them (design section 3.5, D49): the launch recorder (`trace`), the generic
state (`state`), staging, the plan and its digest, the runtime, graphs and the self-check. Method code: these
modules choose which launches run and in which order and compute no value that reaches a stored row; every
tensor operation is inside a step of an op (engine/methods/ops/), which `trace.Recorder.outside` checks."""
