import sqlite3
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import nodes
from graph import build_graph
from state import new_turn

SLIDES = {"5": "a data lake keeps raw files", "6": "a warehouse keeps clean tables"}


class FakeTool:
    def invoke(self, _):
        return dict(SLIDES)


class FakeLLM:
    """Gives scripted reviews, one per call."""

    def __init__(self, reviews, draft="A lake keeps raw files [slide 5]."):
        self.reviews, self.draft, self.mode = list(reviews), draft, "write"

    def _as(self, mode):
        other = FakeLLM([], self.draft)
        other.reviews, other.mode = self.reviews, mode
        return other

    def bind_tools(self, _):
        return self._as("search")

    def with_structured_output(self, _):
        return self._as("review")

    def invoke(self, _):
        if self.mode == "search":
            call = {"name": "search_slides", "args": {"query": "lake"}, "id": "1"}
            return AIMessage(content="", tool_calls=[call])
        if self.mode == "review":
            verdict = self.reviews.pop(0)
            return nodes.Review(problem="" if verdict == "approved" else "fix it", verdict=verdict)
        return AIMessage(content=self.draft)


def run(monkeypatch, llm, checkpointer=None, config=None, question="what is a data lake?"):
    monkeypatch.setattr(nodes, "llm", llm)
    monkeypatch.setattr(nodes, "search_slides", FakeTool())
    path, state = [], None
    graph = build_graph(checkpointer)
    for mode, data in graph.stream(new_turn(question), config=config, stream_mode=["updates", "values"]):
        if mode == "updates":
            path += [n for n in data if n != "Supervisor"]
        else:
            state = data
    return path, state


def test_approved_first_time(monkeypatch):
    path, state = run(monkeypatch, FakeLLM(["approved"]))
    assert path == ["Researcher", "Writer", "Reviewer"]
    assert state["review_status"] == "approved"


def test_rewrite_goes_back_to_writer(monkeypatch):
    path, _ = run(monkeypatch, FakeLLM(["needs_rewrite", "approved"]))
    assert path == ["Researcher", "Writer", "Reviewer", "Writer", "Reviewer"]


def test_research_goes_back_to_researcher(monkeypatch):
    path, _ = run(monkeypatch, FakeLLM(["needs_research", "approved"]))
    assert path == ["Researcher", "Writer", "Reviewer"] * 2


def test_writer_sees_the_complaint_after_new_research(monkeypatch):
    prompts = []

    class SpyLLM(FakeLLM):
        def invoke(self, messages):
            prompts.append(messages[0].content)
            return super().invoke(messages)

    run(monkeypatch, SpyLLM(["needs_research", "approved"]))
    #--> only the writer calls the plain llm, the other agents get their own copy
    assert len(prompts) == 2
    assert "fix it" not in prompts[0] and "fix it" in prompts[1]


def test_loop_stops_at_the_limit(monkeypatch):
    path, state = run(monkeypatch, FakeLLM(["needs_rewrite"] * 10))
    assert path.count("Reviewer") == nodes.MAX_REVISIONS
    assert state["review_status"] == "needs_rewrite"


def test_wrong_citation_is_rejected_without_the_llm(monkeypatch):
    _, state = run(monkeypatch, FakeLLM([], draft="Lakes are big [slide 99]."))
    assert "99" in state["feedback"]


def test_not_covered_is_accepted_after_a_second_search(monkeypatch):
    path, state = run(monkeypatch, FakeLLM(["needs_research"], draft=nodes.NOT_COVERED))
    assert path == ["Researcher", "Writer", "Reviewer"] * 2
    assert state["review_status"] == "approved"


def test_wrong_source_goes_to_the_writer():
    status, problem = nodes.check_rules("A warehouse keeps clean tables [slide 5].", SLIDES)
    assert status == "needs_rewrite" and "Cite slide 6" in problem


def test_unsupported_fact_must_be_deleted():
    status, problem = nodes.check_rules("Neurons learn weights by gradient descent [slide 5].", SLIDES)
    assert status == "needs_rewrite" and "Delete" in problem


def test_good_answers_pass_the_rules():
    assert nodes.check_rules("A warehouse keeps clean tables [slide 6].", SLIDES) == ("", "")
    assert nodes.check_rules(nodes.NOT_COVERED, SLIDES) == ("", "")
    assert nodes.check_rules("Lakes are big.", SLIDES)[0] == "needs_rewrite"


@pytest.mark.parametrize(
    "text, slides",
    [("a [slide 5]", {"5"}), ("a [slides 5, 6]", {"5", "6"}), ("a [Slide 5, slide 6]", {"5", "6"}), ("in 2024 [1]", set())],
)
def test_citation_formats(text, slides):
    assert nodes.cited_slides(text) == slides


def test_memory_survives_a_restart(monkeypatch, tmp_path):
    config = {"configurable": {"thread_id": "t"}}
    for i, question in enumerate(["first question", "second question"]):
        conn = sqlite3.connect(tmp_path / "m.db", check_same_thread=False)  # new connection = new program
        path, state = run(monkeypatch, FakeLLM(["approved"]), SqliteSaver(conn), config, question)
        conn.close()
        #--> all 3 agents must run again, an old "approved" must not skip them
        assert path == ["Researcher", "Writer", "Reviewer"]
        assert len(state["messages"]) == 4 * (i + 1)
    assert state["messages"][0].content == "first question"
