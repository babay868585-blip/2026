"""Hermetic tests for the inductive PyG MixHop + N-GCN relational memory system."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from assistant_2026.memory import InductiveMixHopNGCN, MemoryManager, RelationalGraphEngine
from assistant_2026.memory.graph_gnn import FEATURE_DIM, encode_node_features


class MixHopModelUnitTests(unittest.TestCase):
    def test_inductive_forward_works_across_unseen_graph_sizes(self) -> None:
        model = InductiveMixHopNGCN()
        model.eval()

        # Empty graph
        empty_x = torch.zeros((0, FEATURE_DIM), dtype=torch.float32)
        empty_e = torch.zeros((2, 0), dtype=torch.long)
        self.assertEqual(model.encode(empty_x, empty_e).shape, (0, model.embed_dim))

        # 4-node graph
        x4 = torch.stack(
            [encode_node_features(f"Node {i}", "fact") for i in range(4)], dim=0
        )
        e4 = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        out4 = model.encode(x4, e4)
        self.assertEqual(out4.shape, (4, model.embed_dim))

        # Larger unseen 11-node graph with the exact same model weights
        x11 = torch.stack(
            [encode_node_features(f"Unseen node {i}", "entity") for i in range(11)],
            dim=0,
        )
        e11 = torch.tensor(
            [[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long
        )
        out11 = model.encode(x11, e11)
        self.assertEqual(out11.shape, (11, model.embed_dim))

        reg = model.group_lasso_loss()
        self.assertGreater(float(reg.item()), 0.0)
        profile = model.hop_importance_profile()
        self.assertEqual(set(profile.keys()), {"hop_0", "hop_1", "hop_2"})

    def test_engine_incremental_training_persists_weights(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-gnn-") as tmp:
            weights_path = str(Path(tmp) / "mixhop.pt")
            engine = RelationalGraphEngine(weights_path=weights_path)
            nodes = [
                {"node_id": "s1", "node_type": "session", "label": "Winter travel chat", "importance": 6},
                {"node_id": "f1", "node_type": "fact", "label": "Rohan lives there", "importance": 8},
                {"node_id": "e1", "node_type": "entity", "label": "Manali", "importance": 7},
                {"node_id": "f2", "node_type": "fact", "label": "User likes espresso", "importance": 7},
            ]
            edges = [
                {"src_node": "f1", "dst_node": "s1", "relation": "MENTIONED_IN", "weight": 1.0},
                {"src_node": "f1", "dst_node": "e1", "relation": "ABOUT_ENTITY", "weight": 1.0},
            ]
            loss = engine.fit_incremental(nodes, edges, ["s1", "f1", "e1"], epochs=4)
            self.assertGreater(loss, 0.0)
            self.assertTrue(Path(weights_path).is_file())

            reloaded = RelationalGraphEngine(weights_path=weights_path)
            ranked = reloaded.rank_nodes(nodes, edges, query_text="Manali")
            self.assertEqual(ranked.node_count, 4)
            self.assertIn("f1", ranked.node_scores)
            self.assertEqual(ranked.hop_distances.get("e1"), 1)
            self.assertEqual(ranked.hop_distances.get("f1"), 2)
            self.assertEqual(ranked.hop_distances.get("s1"), 3)


class RelationalSQLiteMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="2026-relmem-")
        self.addCleanup(self._tmp.cleanup)
        self.db_path = str(Path(self._tmp.name) / "memory_2026.db")

    async def test_multi_session_graph_construction_contrasts_and_retrieval(self) -> None:
        s1_payload = {
            "summary": "Kabir introduced his friend Rohan who lives in Manali.",
            "mood": "happy",
            "topics": ["travel", "coffee"],
            "facts": [
                {"text": "User's name is Kabir", "category": "person", "importance": 10},
                {"text": "Rohan lives in Manali", "category": "relationship", "importance": 8},
                {"text": "User loves filter coffee", "category": "preference", "importance": 7},
            ],
            "procedures": [
                {"name": "trek checklist", "trigger_phrase": "going trekking", "steps": "Pack thermal layers and boots"}
            ],
            "preferences": [
                {"rule": "Remind Kabir to carry warm gear for Manali", "importance": 8}
            ],
        }
        s2_payload = {
            "summary": "Kabir updated his coffee habit and asked about Rohan.",
            "mood": "neutral",
            "topics": ["coffee"],
            "facts": [
                {"text": "User no longer likes filter coffee", "category": "preference", "importance": 8},
            ],
            "procedures": [],
            "preferences": [],
        }

        async with MemoryManager(self.db_path, "sess-1") as m1:
            await m1.capture_turn("user", "My name is Kabir and Rohan lives in Manali.")
            await m1.record_failure("Check flights", "flight_tool", "not installed")
            with mock.patch.object(m1, "_call_consolidation_llm", return_value=s1_payload):
                await m1.consolidate_session()

        async with MemoryManager(self.db_path, "sess-2") as m2:
            await m2.capture_turn("user", "Actually I no longer like filter coffee.")
            with mock.patch.object(m2, "_call_consolidation_llm", return_value=s2_payload):
                await m2.consolidate_session()

            # Verify relational edge types in SQLite
            rel_rows = await (
                await m2.db.execute("SELECT DISTINCT relation FROM memory_edges")
            ).fetchall()
            relations = {r["relation"] for r in rel_rows}
            self.assertIn("MENTIONED_IN", relations)
            self.assertIn("ABOUT_ENTITY", relations)
            self.assertIn("NEXT_SESSION", relations)
            self.assertIn("FAILED_ON", relations)
            self.assertIn("CONTRASTS_WITH", relations)

        async with MemoryManager(self.db_path, "sess-3") as m3:
            ctx = await m3.retrieve_context(query="What should I pack when visiting Rohan in Manali?")
            self.assertGreater(ctx["graph_stats"]["nodes"], 0)
            self.assertGreater(ctx["graph_stats"]["edges"], 0)
            self.assertTrue(ctx["graph_insights"])
            block = m3.build_memory_block(ctx)
            self.assertIn("MULTI-HOP RELATIONAL CONTEXT (MixHop / N-GCN)", block)

            q_res = await m3.query_graph("Rohan Manali", limit=5)
            self.assertGreater(len(q_res["results"]), 0)
            self.assertEqual(set(q_res["hop_profile"].keys()), {"hop_0", "hop_1", "hop_2"})

    async def test_backfill_upgrades_legacy_sqlite_rows(self) -> None:
        # Simulate pre-graph SQLite database
        async with MemoryManager(self.db_path, "legacy-init", enable_graph=False) as legacy:
            await legacy.db.execute(
                """INSERT INTO session_index (session_id, started_at, ended_at, turn_count, summary, mood, topics)
                   VALUES ('old-s', '2026-01-01T00:00:00+00:00', '2026-01-01T00:10:00+00:00', 2, 'Old travel chat', 'happy', '["travel"]')"""
            )
            await legacy.db.execute(
                """INSERT INTO semantic_memory (fact, category, importance, source_session, created_at, last_accessed, access_count)
                   VALUES ('User visited Kyoto', 'event', 8, 'old-s', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00', 1)"""
            )
            await legacy.db.commit()

        # Re-open with graph enabled -> should automatically backfill
        async with MemoryManager(self.db_path, "new-s", enable_graph=True) as upgraded:
            q = await upgraded.query_graph("Kyoto travel")
            self.assertGreater(q["node_count"], 0)
            self.assertGreater(q["edge_count"], 0)
            labels = [r["label"] for r in q["results"]]
            self.assertTrue(any("Kyoto" in lbl for lbl in labels))


if __name__ == "__main__":
    unittest.main()
