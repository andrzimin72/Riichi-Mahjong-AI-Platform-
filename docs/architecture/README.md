## Riichi Mahjong AI Platform - C4 Architecture Documentation

This directory contains the complete C4 model documentation for the Mahjong RL project, following [Simon Brown's C4 methodology](https://c4model.com/).

### Diagram Hierarchy

#### Level 1: System Context
*What is the system, who uses it, and what does it interact with?*

- **[1.1 Primary Context](level1_context/1.1_primary_context.md)** — Canonical view of the system, users, and external dependencies
- **[1.2 Data Flow](level1_context/1.2_data_flow.md)** — How data moves through the system from raw logs to research artifacts
- **[1.3 Deployment](level1_context/1.3_deployment.md)** — Physical deployment across workstations, HPC, and cloud

#### Level 2: Containers
*What are the major subsystems?*

- **[Container Diagram](level2_containers.md)** — Data Pipeline, Training Engine, Evaluation, LLM Director, storage

#### Level 3: Components
*How is each container structured internally?*

- **[Training Engine Components](level3_components.md)** — PBT Orchestrator, RL Agent, Environment, Reward Calculator, Curriculum, League

#### Level 4: Code
*How are the components implemented?*

- **[4.1 Model Hierarchy](level4_code/4.1_model_hierarchy.md)** — CNN, Transformer, RLlib wrapper class structure
- **[4.2 Training Sequence](level4_code/4.2_training_sequence.md)** — Runtime interactions during a PBT iteration
- **[4.3 Evaluation Sequence](level4_code/4.3_evaluation_sequence.md)** — Runtime flow during evaluation with LLM analysis
- **[4.4 LLM Director](level4_code/4.4_llm_director.md)** — Internal structure of the 3-mode LLM system
- **[4.5 Data Pipeline](level4_code/4.5_data_pipeline.md)** — Parser, rank filter, dataset, shanten, belief tracker

### Viewing the Diagrams

All diagrams use PlantUML and [Mermaid.js](https://mermaid.js.org/) syntax. View them via:

- **GitHub/GitLab**: Native Mermaid rendering in Markdown files
- **VS Code**: Install the "Mermaid Preview" extension
- **Obsidian**: Native Mermaid support
- **Online**: Paste into [Mermaid Live Editor](https://mermaid.live/)

### Design Principles

1. **Title every diagram** — What does it show?
2. **Label every relationship** — What is the nature of the interaction?
3. **Use consistent notation** — Same shapes/colors mean the same things across diagrams
4. **Progressive disclosure** — Start at Level 1, drill down as needed
5. **Keep diagrams current** — Update when architecture changes

### Contributing

When adding new components or changing the architecture:
1. Identify which C4 level is affected
2. Update the relevant diagram(s)
3. Update this README if adding new diagram files
