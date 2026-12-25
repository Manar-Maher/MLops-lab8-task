from langgraph.graph import END, START, StateGraph

from nodes import researcher_node, reviewer_node, supervisor_node, writer_node
from state import TeamState


def build_graph(checkpointer=None):
    workflow = StateGraph(TeamState)
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("Researcher", researcher_node)
    workflow.add_node("Writer", writer_node)
    workflow.add_node("Reviewer", reviewer_node)

    workflow.add_edge(START, "Supervisor")
    #--> every agent reports back to the supervisor, that is what makes the loop possible
    workflow.add_edge("Researcher", "Supervisor")
    workflow.add_edge("Writer", "Supervisor")
    workflow.add_edge("Reviewer", "Supervisor")
    workflow.add_conditional_edges(
        "Supervisor",
        lambda state: state["next_step"],
        {"Researcher": "Researcher", "Writer": "Writer", "Reviewer": "Reviewer", "FINISH": END},
    )
    return workflow.compile(checkpointer=checkpointer)
