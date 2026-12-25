"""Saves the graph picture. Uses the free mermaid.ink site, so it needs internet."""
from pathlib import Path

from graph import build_graph

out = Path(__file__).resolve().parent.parent / "agent_graph.png"
out.write_bytes(build_graph().get_graph().draw_mermaid_png())
print(f"saved {out}")
