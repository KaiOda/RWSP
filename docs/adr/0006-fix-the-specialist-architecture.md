---
status: accepted
---

# Give all specialists the same public architecture

The evaluator owns one public specialist architecture, including its parameter shapes and forward pass, and the neural programmer supplies its weight values. Generated weights may encode a circuit for a shared interpreter or store a truth table computed by the neural programmer, subject to the common budget. This isolates weight generation and makes specialization efficiency a separate empirical comparison against a generic evaluator.

Choose the architecture using a human-engineered neural programmer that can generate correct specialists across the admitted difficulty range, including the hardest circuits in the pilot.
