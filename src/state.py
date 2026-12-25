from typing import Annotated, List, TypedDict

from langgraph.graph.message import add_messages


class TeamState(TypedDict):
    #--> add_messages appends instead of overwriting, so old questions stay in memory
    messages: Annotated[List, add_messages]
    question: str        # the question the team is working on now
    notes: dict          # slide number -> slide text, filled by the Researcher
    nothing_new: bool    # True if a repeated search found no new slides
    draft: str           # answer from the Writer
    review_status: str   # "", "approved", "needs_research" or "needs_rewrite"
    feedback: str        # what the Reviewer wants fixed
    revisions: int       # how many times the Reviewer sent the work back
    next_step: str       # decided by the Supervisor


def new_turn(question: str) -> dict:
    """Input for one new question."""
    from langchain_core.messages import HumanMessage

    #--> the checkpointer keeps the old draft and review, so reset them or the
    #    supervisor thinks the new question is already approved
    return {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "notes": {},
        "nothing_new": False,
        "draft": "",
        "review_status": "",
        "feedback": "",
        "revisions": 0,
        "next_step": "",
    }
