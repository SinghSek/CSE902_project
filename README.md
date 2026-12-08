# Pseudo Mixture-of-Experts through Component-Wise Adaptive Retrieval

## Multi-Stage process that answers queries over all related components
### Stage 1: Component Identification
  - Utilize a pre-built component table to match relevant components to a query
  - Output a list of relevant components, their descriptions and the rationale behind their choice
### Stage 2: Broad Retrieval
  - Carry out Broad Retrieval of chunks relevant to the query
  - Output a large list of chunks and their relevant metadata (> 100 chunks)
### Stage 3: Component-Wise Chunk Filtering and Pseudo-Expert Creation
  - Filter chunks by component and create an "expert" for each component
  - Pseudo-Expert is responsible for responding to the query for that specific component
### Stage 4: Pseudo-Expert Inference
  - Each Pseudo-Expert answers the query given chunks relative to their component
### Stage 5: Answer aggregation
  - Aggregator consolidates all responses into a single response to the initial use query


## Goal: Comprehensive query answering over a large search space for complex systems
  - Q/A is used as a metric for testing
  - Value here is in being able to comprehensively search the entire space for relevant answers, the final aggregation acts as a bottleneck
  - Extensions can take advantage of this by decomposing each query into multiple sub-claims on a component-wise basis, or given a set of questions, create a set of pseudo-experts
## Expected Advantages:
  - Sequentially calling a single LLM prevents multiple LLMs from needing to be loaded in memory
  - Context can be introduced over multiple inferences, preventing hallucination associated with context-rot from retrieving a massive amount of data
  - Prior MoE works rely on fine-tuning and creating a fixed-set of Experts over different areas, this work requires no fine-tuning and creates an adaptive number of experts, depending on the     number of components relevant to a query

