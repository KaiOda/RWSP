---
status: accepted
---

# Generate specialist weights in the neural programmer

The evaluator encodes the task specification, runs the frozen neural programmer (B), and validates and packs the emitted tensors for the specialist (C). B’s neural computation performs the entire mapping from the encoded specification to C’s weight values. This boundary attributes specialist weight generation to B and gives conventional weight compilers a clear role as baselines.
