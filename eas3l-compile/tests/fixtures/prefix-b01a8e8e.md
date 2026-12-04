# Prefix compiler compatibility snapshot

`prefix-b01a8e8e.json` records the actual output of the compiler as it stood
before the prefix planner. The input cases are declared in
`../compile_prefix_cases/mod.rs`. This fixture is independent of the new prefix
planner: capture compiled a verbatim copy of the original `compile.rs`, whose
SHA-256 is `d8804de4a528f76fa4c1bb77234ca58bce4e58af36e24521fe06bf976a3b39b5`.

All twelve 32-bit instruction words are recorded, including signed-zero and
unused payload lanes. Consecutive identical instructions are stored as
`[count, words]` runs without loss. Scope frame words use exact f64 bits; slot
and scalar words use exact f32/integer bits. The snapshot also includes slot
writebacks, truncation, taper presence, and register/point scratch peaks.

The 45 inputs cover scope interleaving, deferred leaves, target-first order,
raw Array compatibility, unary/fence/Infill payloads, both loft forms, path
sweep caps, invalid targets, cycles across Carve hull mode, repeated sources,
and exact/over-cap tapes. Historical semantic fixtures remain unchanged.
Future intentional tape changes require an explicitly reviewed replacement;
the normal test never writes this snapshot.
