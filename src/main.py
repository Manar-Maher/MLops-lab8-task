"""MLOps study team.

python src/main.py                                 chat mode
python src/main.py --thread demo "question"        one question, then exit
python src/main.py --thread demo --history         show what is saved for a thread
"""
import argparse
import sqlite3
import sys
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from graph import build_graph
from nodes import MODEL
from state import new_turn

DB_PATH = Path(__file__).resolve().parent.parent / "memory.db"


def ask(graph, config, question):
    print(f"\n[Student] {question}")
    #--> "updates" gives only what each node changed, so the log shows who did what
    for event in graph.stream(new_turn(question), config=config, stream_mode="updates"):
        for node, update in event.items():
            if node == "Supervisor":
                print(f"\n[Supervisor] next -> {update['next_step']}")
            else:
                print(f"[{node}] {update['messages'][-1].content}")

    state = graph.get_state(config).values
    print("\n=== FINAL ANSWER ===")
    print(state["draft"])
    print(f"(review: {state['review_status']}, sent back {state['revisions']} time(s))")


def show_history(graph, config):
    state = graph.get_state(config)
    if not state.values:
        print("Nothing saved for this thread.")
        return
    print(f"checkpoints saved: {len(list(graph.get_state_history(config)))}")
    for m in state.values["messages"]:
        if m.name in (None, "Writer"):
            print(f"- {m.name or 'Student'}: {m.content[:100]!r}")


def main():
    parser = argparse.ArgumentParser(description="MLOps study team")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--thread", default="default", help="conversation id")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    #--> sqlite file, not MemorySaver, bc MemorySaver is lost when the program closes
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    try:
        graph = build_graph(SqliteSaver(conn))
        config = {"configurable": {"thread_id": args.thread}}
        saved = len(graph.get_state(config).values.get("messages", []))
        print(f"--- MLOps Study Team | model: {MODEL} | thread: {args.thread} | messages in memory: {saved} ---")

        if args.history:
            show_history(graph, config)
        elif args.question:
            ask(graph, config, args.question)
        else:
            while (question := input("\nQuestion (or quit): ").strip()).lower() not in ("quit", "exit"):
                if question:
                    ask(graph, config, question)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
