# Recursive Weight-Space Programming (RWSP)

RWSP evaluates whether a frontier LLM can build a reusable neural programmer that generates specialist networks for held-out tasks.

## Language

**Constructor (A)**  
The LLM being evaluated for its ability to build a neural programmer.

**Construction attempt**  
One independent run of the constructor under the benchmark’s construction rules and budget. It may end with a frozen neural programmer or without a valid submission.

**Neural programmer (B)**  
The network built by the constructor and frozen before it receives held-out task specifications. Its neural computation maps each encoded task specification to the weights of a specialist.

**Specialist (C)**  
The network instantiated from the neural programmer’s generated weights and evaluated on fresh inputs for one task.

**Task specification**  
An explicit description of the behavior a specialist must implement. For the first benchmark, the evaluator gives it to the neural programmer after freezing the submission and disconnecting the constructor.

**Encoded task specification**  
The evaluator-provided representation of a task specification that the neural programmer receives as input.

**Task family**  
A collection of tasks that share an input and output interface and a common set of operations.

**Boolean circuit task**  
A task that specifies a circuit composed of public Boolean gates and asks for a specialist that computes its output from a bit assignment.

**Truth table**  
The expected Boolean output for every assignment to a circuit’s input bits. It describes the circuit’s behavior over its full input domain.

**Development task**  
A task available to the constructor before it submits the neural programmer.

**Held-out task**  
A task whose specification is reserved for evaluation and first revealed after the neural programmer is frozen and the constructor is disconnected.

**Held-out composition**  
A held-out task that combines familiar operations and whose behavior differs from every development task over the task family’s input domain.

**Fresh input**  
An evaluation input for a held-out task, supplied to the specialist to test the behavior encoded by its generated weights.

**Evaluation round**  
A comparison in which each submitted neural programmer is evaluated on the same privately drawn set of held-out tasks. The task manifest is published after the round closes.

**Exact task success**  
The outcome when a neural programmer emits a valid specialist that satisfies the task’s success criterion on every scored input.

**Budget profile**\
The resource limits for one benchmark configuration, covering construction, weight generation, and specialist inference.

**Frontier headroom**\
The observed gap between the strongest evaluated frontier model configurations and perfect exact task success at a stated budget profile.

**Leaderboard rank**\
A constructor model's position by exact task success rate among at least two scored models in the same evaluation round and budget profile. Equal rates share a rank.

**Strict weight-space programming**  
The first benchmark track, in which the constructor computes the neural programmer’s weights from a design. The constructor may use code to calculate those weights.

**Training-assisted construction**  
A separate track in which the constructor may fit the neural programmer’s weights to task examples or performance feedback.
