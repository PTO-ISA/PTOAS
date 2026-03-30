# PTO Micro Instruction Set Branch Audit

This tree vendors the PTO micro-instruction surface from the external
`feature-vpto-backend` branch into the existing `mlir::pto` dialect.

Current scope:

- Keep the imported low-level PTO Micro Instruction Set micro surface in-tree under `pto.*`.
- Keep the external branch only as a historical source reference, not a build dependency.
- Use [vpto-manifest.json](/Users/zhoubot/github/pto-org/PTOAS/docs/vpto-manifest.json) as the local micro-op inventory baseline.

Non-goals for this import:

- Reopening historical tile-op parity work such as `tassign` / `tsync` unless it directly supports PTO Micro Instruction Set shared infrastructure.
- Creating a separate `vpto` dialect.
- Depending on the external branch at build or test time.
