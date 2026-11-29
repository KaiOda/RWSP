---
status: accepted
---

# Use Boolean circuits and check every input assignment

The first RWSP pilot uses small Boolean circuits built from public gates. For each circuit, the evaluator compares the generated specialist’s output with the circuit’s specified output on every assignment to its input bits. The finite input domain also allows the evaluator to compare complete truth tables when applying the held-out behavior rule in [ADR 0004](0004-hold-out-compositions-with-distinct-behavior.md).
