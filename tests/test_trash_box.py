"""tests/test_trash_box.py — Unit tests for trash_box.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from trash_box import TrashBox, record_trash


class TestTrashBox:

    def test_record_and_list(self):
        box = TrashBox()
        entry = box.record(
            input_text="eating lunch",
            memory_type="OTHER",
            memory_scope="TEMPORARY",
            reason="transient",
            scoring_skipped=True,
        )
        assert entry["input"] == "eating lunch"
        assert entry["decision"] == "TRASH"
        assert entry["scoring_skipped"] is True
        assert len(box.entries()) == 1

        box.clear()
        assert len(box.entries()) == 0

    def test_record_with_scores(self):
        box = TrashBox()
        entry = box.record(
            input_text="a vague memory",
            memory_type="EPISODIC",
            memory_scope="POTENTIAL_LONG_TERM",
            reason="low importance",
            final_score=0.42,
            threshold=0.70,
            scoring_skipped=False,
        )
        assert entry["final_score"] == 0.42
        assert entry["threshold"] == 0.70

    def test_module_level_record_trash(self):
        entry = record_trash(
            input_text="global test",
            memory_type="OTHER",
            memory_scope="TEMPORARY",
            reason="test",
        )
        assert entry["input"] == "global test"
