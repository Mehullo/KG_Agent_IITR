"""Day 3 OOP + JSON drill: Entity/Edge dataclasses and an in-memory KG store.

Mirrors the GraphRAG indexing pattern (normalized nodes/edges, O(1) dict
aggregation, and JSON disk checkpointing).
"""

from dataclasses import dataclass, field, asdict
import json


@dataclass
class Entity:
    """Normalized knowledge-graph node with accumulated descriptions."""

    name: str
    entity_type: str
    # Use default_factory so each instance gets its own list (avoids shared mutable default).
    descriptions: list[str] = field(default_factory=list)

    def __post_init__(self):
        # Normalize names so case/whitespace variants collapse into one KG node.
        self.name = self.name.strip().upper()
        self.entity_type = self.entity_type.strip().upper()
        if not self.name or not self.entity_type:
            raise ValueError("Name and entity_type must be non-empty strings.")
        self.descriptions = [desc.strip() for desc in self.descriptions]


@dataclass
class Edge:
    """Normalized directed relationship between two entities with occurrence weight."""

    source: str
    target: str
    relationship: str
    weight: int = 1
    descriptions: list[str] = field(default_factory=list)

    def __post_init__(self):
        # Normalize endpoints so edge tuple keys match normalized Entity.name values.
        self.source = self.source.strip().upper()
        self.target = self.target.strip().upper()
        self.relationship = self.relationship.strip().upper()
        if not self.relationship:
            raise ValueError("Relationship must be non-empty string.")
        if not self.source or not self.target:
            raise ValueError("Source and target must be non-empty strings.")


class MiniGraphStore:
    """In-memory knowledge graph supporting O(1) entity/edge aggregation and JSON I/O."""

    def __init__(self):
        # Dicts give O(1) average lookup/merge instead of O(V) or O(E) linear scans.
        self.entities: dict[str, Entity] = {}
        self.edges: dict[tuple[str, str], Edge] = {}

    def add_entity(self, entity: Entity) -> None:
        """Insert a new entity or merge unique descriptions into an existing one."""
        if entity.name in self.entities:
            for desc in entity.descriptions:
                if desc not in self.entities[entity.name].descriptions:
                    self.entities[entity.name].descriptions.append(desc)
        else:
            self.entities[entity.name] = entity

    def add_edge(self, edge: Edge) -> None:
        """Insert a new edge or increment weight and merge descriptions on duplicates."""
        key = (edge.source, edge.target)
        if key in self.edges:
            self.edges[key].weight += edge.weight
            for desc in edge.descriptions:
                if desc not in self.edges[key].descriptions:
                    self.edges[key].descriptions.append(desc)
        else:
            self.edges[key] = edge

    def save_to_json(self, filepath: str) -> None:
        """Serialize entities and edges as lists of dicts (JSON keys must be strings, not tuples)."""
        payload = {
            "entities": [asdict(e) for e in self.entities.values()],
            "edges": [asdict(e) for e in self.edges.values()],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_from_json(cls, filepath: str) -> "MiniGraphStore":
        """Reconstruct a MiniGraphStore from a JSON checkpoint on disk."""
        store = cls()
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                payload = json.load(f)
            for item in payload.get("entities", []):
                store.add_entity(Entity(**item))
            for item in payload.get("edges", []):
                store.add_edge(Edge(**item))
        except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Failed to load graph store from {filepath}: {exc}") from exc
        return store


if __name__ == "__main__":
    original = MiniGraphStore()

    # 5 sample facts (including a duplicate entity and a duplicate edge)
    original.add_entity(Entity("Microsoft", "Organization", ["Tech company"]))
    original.add_entity(Entity("Microsoft", "Organization", ["Created GraphRAG"]))
    original.add_entity(Entity("GraphRAG", "System", ["Graph-based RAG framework"]))
    original.add_entity(Entity("Leiden", "Algorithm", ["Hierarchical community detection"]))
    original.add_entity(Entity("Vector RAG", "System", ["Chunk similarity baseline"]))

    original.add_edge(Edge("Microsoft", "GraphRAG", "DEVELOPED", descriptions=["Published 2024 paper"]))
    original.add_edge(Edge("Microsoft", "GraphRAG", "DEVELOPED", descriptions=["Open-sourced repo"]))
    original.add_edge(Edge("GraphRAG", "Leiden", "USES", descriptions=["Clusters entities"]))
    original.add_edge(Edge("GraphRAG", "Vector RAG", "OUTPERFORMS", descriptions=["Better on global queries"]))

    json_path = "entities.json"
    original.save_to_json(json_path)
    reloaded = MiniGraphStore.load_from_json(json_path)

    assert reloaded.entities == original.entities, "Entities mismatch after reload!"
    assert reloaded.edges == original.edges, "Edges mismatch after reload!"
    assert reloaded.edges[("MICROSOFT", "GRAPHRAG")].weight == 2

    print("Round-trip passed!")
    print(f"Entities: {len(reloaded.entities)} | Edges: {len(reloaded.edges)}")
    print("Duplicate edge weight:", reloaded.edges[("MICROSOFT", "GRAPHRAG")].weight)