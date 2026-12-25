import app.config as cfg
from app.graph import graph

inputs = {"messages": [{"role": "user", "content": "What does Lilian Weng say about types of reward hacking?"}]}

for chunk in graph.stream(inputs, stream_mode = "values"):
    chunk["messages"][-1].pretty_print()
