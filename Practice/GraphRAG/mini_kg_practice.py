"""Phase 1 Milestone: Mini Knowledge Graph with raw adjacency dicts, NetworkX, and BFS.

Demonstrates O(1) duplicate edge aggregation, degree-based node ranking
(used in GraphRAG Sec. 3.1.5 prompt packing), and O(V + E) unweighted shortest-path BFS.
"""

from collections import defaultdict, deque
import networkx as nx
import matplotlib.pyplot as plt

triples = [
    ("Alice", "knows", "Bob"),
    ("Bob", "knows", "Charlie"),
    ("Charlie", "knows", "David"),
    ("David", "knows", "Eve"),
    ("Eve", "knows", "Frank"),
    ("Bob", "knows", "Charlie"),
    ("Alice", "knows", "Charlie"),
    ("David", "knows", "Bob"),
]

# Nested dict gives O(1) average lookup/update when merging duplicate (src, tgt) edges.
adj: dict[str, dict[str, int]] = defaultdict(dict)
G = nx.DiGraph()

for src, rel, tgt in triples:
    if tgt not in adj[src]:
        adj[src][tgt] = 0
    adj[src][tgt] += 1
    # Collapse parallel edges into a single weighted edge, mirroring GraphRAG's KG store.
    if G.has_edge(src, tgt):
        G[src][tgt]["weight"] += 1
    else:
        G.add_edge(src, tgt, relation=rel, weight=1)

print(dict(adj))
print(list(G.edges(data=True)))
# High-degree hubs are prioritized in GraphRAG when packing context into token-limited prompts.
print("Top 3 nodes by degree:", sorted(G.degree(), key=lambda x: x[1], reverse=True)[:3])
nx.draw(G, with_labels=True, node_color='lightblue', font_size=10, font_weight='bold', arrowsize=20)
plt.show()

def bfs_shortest_path(adj, start, goal):
    """Return the unweighted shortest path from start to goal via BFS, or None if unreachable.

    Explores level-by-level in O(V + E) time (excluding path list copying) using a FIFO deque
    and a visited set to prevent cycles in directed graphs.
    """
    vis = {start}
    q = deque([(start, [start])]) #Contains the starting node and the path itself
    while q:
        node, path = q.popleft()
        if node == goal:
            return path
        for neighbor in adj[node]:
            if neighbor not in vis:
                vis.add(neighbor)
                q.append((neighbor, path + [neighbor]))
    return None
start = "Alice"
goal = "Frank"
bfs = bfs_shortest_path(adj, start, goal)
print("BFS traversal from", start, "to", goal, ":", bfs)
print("Shortest path from using NetworkX", start, "to", goal, ":", nx.shortest_path(G, start, goal))

