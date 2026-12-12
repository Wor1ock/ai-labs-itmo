# Laboratory work 6: minimal agent for your own task

Goal: build a minimal LLM agent for a small applied task of your choice. Call the model API directly. Write the agent loop yourself. Do not use agent frameworks.

## Required properties

- at least two tools of your own;
- a message history and an iteration limit;
- a task that needs several tool calls in sequence;
- one error or boundary scenario.

## Deliverable

- a Jupyter Notebook without API keys;
- examples of the agent work;
- a short conclusion about the capabilities and the limits of the agent.

The scenario shows the full loop: the model calls a tool, reads the result, then decides the next step.
The error case shows how the agent stops or recovers when a tool fails or returns bad data.
