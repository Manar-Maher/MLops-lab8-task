# MLOps Lab 8: Study Team (LangGraph multi-agent system)

a small team of agents that answers questions about the AIS477 "MLOps Journey" lecture slides.
every fact in the answer should say which slide it came from. everything runs locally with ollama.

## the team

| node | job |
|---|---|
| **Supervisor** | reads the state and picks who works next. it never searches or writes |
| **Researcher** | picks keywords and calls the `search_slides` tool |
| **Writer** | writes a short answer using only the slides that were found |
| **Reviewer** | approves the answer, or sends it back to the Writer or the Researcher |

![agent graph](agent_graph.png)

solid arrows are normal edges, dotted arrows are the conditional edges.

## how it meets the requirements

| requirement | where |
|---|---|
| at least two specialised agents | Researcher, Writer and Reviewer in `src/nodes.py` |
| supervisor / router | `supervisor_node` in `src/nodes.py` |
| memory with a checkpointer | `SqliteSaver` in `src/main.py`, saved in `memory.db` |
| conditional edge with a loop | `add_conditional_edges` in `src/graph.py` |
| diagram | `agent_graph.png` |
| log of a successful run | `logs/successful_run.log` |

## how to run

needs python 3.12 and [ollama](https://ollama.com).

```powershell
ollama pull qwen3:4b-instruct
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

put the lecture file at `data/AIS477_MLOps_Journey.pptx` (it is not in the repo bc it belongs to the course), then:

```powershell
.venv\Scripts\python src/main.py --thread demo "What is a feature store?"
.venv\Scripts\python src/main.py --thread demo --history
.venv\Scripts\python src/main.py
.venv\Scripts\python -m pytest tests
```

the third command is chat mode. to try another model set `TEAM_MODEL`.

## design choices

- **the supervisor uses rules, not an llm.** the order of work is known, and a small model can route wrong.
- **sqlite and not MemorySaver**, bc MemorySaver is lost when the program closes. in the log the second question
  runs as a new program and still understands that "it" means the feature store.
- **the reviewer has two checks.** code compares every cited sentence with the slide it names, then the llm checks the
  meaning. i added the code check bc the llm alone approved an answer that cited an AutoML slide for a data lake fact.
- **a sentence no slide supports gets deleted by the Writer**, not researched again, bc searching for an invented
  sentence only brought unrelated slides. new research is only for parts of the question that are not answered yet.
- **the loop stops after 3 rejections**, so the agents cant argue forever. the final line says if the answer was approved or not.

## limits

- all agents use the same 4b model, so the reviewer can miss mistakes the writer makes.
- the citation check compares words, not meaning, so a wrong detail that uses the right words can pass.
- the search matches words, not meaning, so a question with very different words can miss the right slide.
- slide numbers are the powerpoint numbers. the number printed at the bottom of a slide can be different.
