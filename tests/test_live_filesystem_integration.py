"""Live filesystem integration against a real temporary directory.

These exercise the actual tool implementations and verify the resulting on-disk
state. They are safe (a dedicated temp directory, cleaned up) and deterministic,
so they run in the ordinary suite. They are integration tests, not mocks.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from computer.filesystem import (
    FilesystemCopyTool,
    FilesystemCreateFolderTool,
    FilesystemMoveTool,
    FilesystemReadTool,
    FilesystemWriteTool,
)
from reasoning.verifier import TaskVerifier


class LiveFilesystemIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.verifier = TaskVerifier()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_write_then_read_back_matches(self):
        write = FilesystemWriteTool(root=self.root).execute({"path": "note.txt", "text": "Atlas live"})
        self.assertTrue(write.success, write.error)
        self.assertTrue(write.output["exists"])
        self.assertTrue(write.output["content_verified"])
        self.assertEqual((self.root / "note.txt").read_text(encoding="utf-8"), "Atlas live")

        read = FilesystemReadTool(root=self.root).execute({"path": "note.txt"})
        self.assertTrue(read.success, read.error)
        self.assertEqual(read.output["content"], "Atlas live")

        outcome = self.verifier.verify("filesystem.write", write.output, success=True)
        self.assertEqual(outcome.status, "verified")

    def test_overwrite_replaces_content(self):
        tool = FilesystemWriteTool(root=self.root)
        self.assertTrue(tool.execute({"path": "f.txt", "text": "one"}).success)
        self.assertFalse(tool.execute({"path": "f.txt", "text": "two"}).success)  # no overwrite flag
        self.assertTrue(tool.execute({"path": "f.txt", "text": "two", "overwrite": True}).success)
        self.assertEqual((self.root / "f.txt").read_text(encoding="utf-8"), "two")

    def test_create_folder_and_nested_write(self):
        folder = FilesystemCreateFolderTool(root=self.root).execute({"path": "sub"})
        self.assertTrue(folder.success, folder.error)
        self.assertTrue(folder.output["exists"])
        self.assertTrue((self.root / "sub").is_dir())

        write = FilesystemWriteTool(root=self.root).execute({"path": "sub/deep.txt", "text": "nested"})
        self.assertTrue(write.success, write.error)
        self.assertEqual((self.root / "sub" / "deep.txt").read_text(encoding="utf-8"), "nested")

    def test_copy_and_move_verify_destination(self):
        FilesystemWriteTool(root=self.root).execute({"path": "src.txt", "text": "payload"})

        copy = FilesystemCopyTool(root=self.root).execute({"source": "src.txt", "destination": "copy.txt"})
        self.assertTrue(copy.success, copy.error)
        self.assertTrue(copy.output["destination_exists"])
        self.assertEqual((self.root / "copy.txt").read_text(encoding="utf-8"), "payload")

        move = FilesystemMoveTool(root=self.root).execute({"source": "src.txt", "destination": "moved.txt"})
        self.assertTrue(move.success, move.error)
        self.assertTrue(move.output["destination_exists"])
        self.assertFalse((self.root / "src.txt").exists())
        self.assertEqual((self.root / "moved.txt").read_text(encoding="utf-8"), "payload")

        self.assertEqual(self.verifier.verify("filesystem.move", move.output, True).status, "verified")

    def test_missing_source_fails_honestly(self):
        move = FilesystemMoveTool(root=self.root).execute({"source": "ghost.txt", "destination": "x.txt"})
        self.assertFalse(move.success)
        copy = FilesystemCopyTool(root=self.root).execute({"source": "ghost.txt", "destination": "y.txt"})
        self.assertFalse(copy.success)

    def test_write_outside_root_is_rejected(self):
        outside = self.root.parent / "outside-atlas-test.txt"
        result = FilesystemWriteTool(root=self.root).execute({"path": str(outside), "text": "no"})
        self.assertFalse(result.success)
        self.assertFalse(outside.exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()