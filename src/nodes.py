import os
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from tools import search_slides, tokenize

MODEL = os.getenv("TEAM_MODEL", "qwen3:4b-instruct")
MAX_REVISIONS = 3
NOT_COVERED = "The slides do not cover this."

#--> num_ctx is bigger than the default bc the slides are pasted in the prompt
llm = ChatOllama(model=MODEL, temperature=0, num_ctx=8192)


class Review(BaseModel):
    """The Reviewer's decision."""

    problem: str = Field(description="One sentence: which fact is wrong or missing. Empty if nothing.")
    verdict: str = Field(description="approved, needs_research or needs_rewrite")


# --- Supervisor ---
def supervisor_node(state):
    """Only routes. It never searches or writes."""
    #--> plain rules, not an llm, bc the order is known and a small model can route wrong
    if state["review_status"] == "approved":
        step = "FINISH"
    elif state["revisions"] >= MAX_REVISIONS:
        step = "FINISH"  #--> stops an endless loop if they never agree
    elif not state["notes"] or state["review_status"] == "needs_research":
        step = "Researcher"
    elif not state["draft"] or state["review_status"] == "needs_rewrite":
        step = "Writer"
    else:
        step = "Reviewer"
    return {"next_step": step}


# --- Agent 1: Researcher ---
def researcher_node(state):
    """Picks search keywords, then calls the search_slides tool."""
    #--> older messages are what lets a follow-up like "which one is cheaper?" make sense
    history = "\n".join(
        f"{m.name or 'Student'}: {m.content[:400]}"
        for m in state["messages"][:-1]
        if m.name in (None, "Writer")
    )
    prompt = f"""You are a Researcher. You find lecture slides that answer a student's question.

Earlier conversation:
{history or "(none)"}

Current question: {state["question"]}
{"The Reviewer said this is missing: " + state["feedback"] if state["feedback"] else ""}

Call search_slides once for each separate topic in the question (at most 3 calls).
If the question points back to the earlier conversation, search for the real topic names."""

    response = llm.bind_tools([search_slides]).invoke(
        [SystemMessage(content=prompt), HumanMessage(content=state["question"])]
    )
    queries = [c["args"].get("query", "") for c in response.tool_calls][:3]
    #--> small models sometimes forget to call the tool, so fall back to the question
    queries = [q for q in queries if q.strip()] or [state["question"]]

    notes = dict(state["notes"])
    for query in queries:
        notes.update(search_slides.invoke({"query": query}))

    found = ", ".join(sorted(notes, key=int)) or "nothing"
    return {
        "messages": [AIMessage(content=f"Searched: {queries}. Slides: {found}", name="Researcher")],
        #--> keep the dict non-empty even with no hits, else the supervisor sends it back here forever
        "notes": notes or {"0": "No slide matches this question."},
        "nothing_new": bool(state["notes"]) and notes == state["notes"],
        "review_status": "",
        "draft": "",
    }


def format_notes(notes: dict) -> str:
    return "\n\n".join(f"<slide {n}>\n{notes[n]}\n</slide {n}>" for n in sorted(notes, key=int))


# --- Agent 2: Writer ---
def writer_node(state):
    """Writes the answer from the notes only."""
    fix = ""
    if state["draft"] and state["feedback"]:
        fix = f"""
Your previous draft:
{state["draft"]}

The Reviewer rejected it: {state["feedback"]}
Fix exactly that."""
    elif state["feedback"]:
        #--> after new research the draft is empty, but without the complaint the writer repeats the same mistake
        fix = f"""
The Reviewer rejected an earlier answer: {state["feedback"]}
Use the slides to fix that. If the slides still do not support a sentence, leave that sentence out."""
    prompt = f"""You are a Writer who explains MLOps to students.
Use ONLY the slides below. If they do not contain the answer, reply only: "{NOT_COVERED}"

{format_notes(state["notes"])}
{fix}
Rules:
- at most 120 words, simple language
- end every sentence that states a fact with its source, like [slide 12]
- answer every part of the question"""
    response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=state["question"])])
    return {
        "messages": [AIMessage(content=response.content, name="Writer")],
        "draft": response.content,
        "review_status": "",
    }


def cited_slides(text: str) -> set[str]:
    #--> handles [slide 12], [slides 12, 13] and [slide 12, slide 13]
    return {n for block in re.findall(r"\[slides?([^\]]*)\]", text, re.I) for n in re.findall(r"\d+", block)}


def overlap(text: str, slide: str) -> float:
    """Share of the words in text that are also in the slide."""
    words = set(tokenize(text))
    return len(words & set(tokenize(slide))) / len(words) if words else 1.0


def check_sources(draft: str, notes: dict) -> tuple[str, str]:
    """Compares each cited sentence with the slide it names."""
    #--> the llm reviewer approved answers that cited a slide about another topic, so code checks it
    for text, block in re.findall(r"(.*?)\[slides?([^\]]*)\]", draft, re.I | re.DOTALL):
        cited = re.findall(r"\d+", block)
        text = text.strip(" .,;\n")
        if not text or not cited:
            continue
        score = overlap(text, " ".join(notes[n] for n in cited))
        best = max(notes, key=lambda n: overlap(text, notes[n]))
        best_score = overlap(text, notes[best])
        if score >= 0.3 and best_score - score < 0.4:
            continue
        if best_score < 0.5:
            #--> not needs_research, bc searching for an invented sentence only brings unrelated slides
            return "needs_rewrite", f'No slide supports: "{text}". Delete this sentence and keep the rest.'
        return "needs_rewrite", f'Slide {", ".join(cited)} is the wrong source for: "{text}". Cite slide {best}.'
    return "", ""


def check_rules(draft: str, notes: dict) -> tuple[str, str]:
    """Checks that code can do better than an llm. Returns (status, problem), empty if all good."""
    cited = cited_slides(draft)
    if not cited and (notes.keys() == {"0"} or NOT_COVERED.lower() in draft.lower()):
        return "", ""  #--> "not covered" has nothing to cite, the llm reviewer checks if it is true
    if not cited:
        return "needs_rewrite", "The answer has no citations. Add [slide N] after each fact."
    if cited - notes.keys():
        wrong = ", ".join(sorted(cited - notes.keys(), key=int))
        return "needs_rewrite", f"Slides {wrong} were never found by the Researcher. Cite only the given slides."
    if len(draft.split()) > 150:
        return "needs_rewrite", f"The answer has {len(draft.split())} words. Cut it to 120 words."
    return check_sources(draft, notes)


# --- Agent 3: Reviewer ---
def reviewer_node(state):
    """Approves the draft or says who has to fix it."""
    status, problem = check_rules(state["draft"], state["notes"])
    if state["nothing_new"] and NOT_COVERED.lower() in state["draft"].lower():
        #--> we already searched twice and got the same slides, a third time wont help
        status = "approved"
    elif not problem:
        prompt = f"""You are a strict Reviewer. Check a draft answer against the lecture slides.

Question: {state["question"]}

Slides:
{format_notes(state["notes"])}

Draft:
{state["draft"]}

Choose the verdict:
- needs_research: a part of the question is not answered bc these slides do not contain it
- needs_rewrite: the slides contain the answer but the draft misses it or says something the slides do not say
- approved: every part is answered and supported by the slides
- if the draft says the slides do not cover the question and that is true, the verdict is approved"""
        review = llm.with_structured_output(Review).invoke([HumanMessage(content=prompt)])
        status, problem = review.verdict.strip().lower(), review.problem
        if status not in ("approved", "needs_research", "needs_rewrite"):
            status = "needs_rewrite"

    approved = status == "approved"
    text = "APPROVED" if approved else f"{status.upper()}: {problem}"
    return {
        "messages": [AIMessage(content=text, name="Reviewer")],
        "review_status": status,
        "feedback": "" if approved else problem,
        "revisions": state["revisions"] + (0 if approved else 1),
    }
