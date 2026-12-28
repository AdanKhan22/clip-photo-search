"""Checks for the indexer and the offline search.   Run: python -m unittest discover tests"""
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clip_search import ClipEncoder, ImageIndex, build_index


def no_internet(*args, **kwargs):
    raise AssertionError("The program tried to use the network")


class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block = mock.patch.object(socket.socket, "connect", no_internet)
        cls.block.start()  # every test below runs with the network blocked
        cls.addClassCleanup(cls.block.stop)
        cls.encoder = ClipEncoder()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / "images"
        (self.folder / "sub").mkdir(parents=True)
        self.saved = Path(temporary.name) / "index.npz"
        Image.new("RGB", (400, 200), "red").save(self.folder / "one.png")
        Image.new("RGB", (200, 400), "blue").save(self.folder / "sub" / "تصویر 2.jpg")

    def test_finds_the_right_colour(self):
        index, _ = build_index(self.encoder, self.folder)
        best = index.search(self.encoder, "a plain red image")[0]
        self.assertEqual(Path(best[1]).name, "one.png")

    def test_save_and_load_give_the_same_results(self):
        index, _ = build_index(self.encoder, self.folder)
        index.save(self.saved)
        loaded = ImageIndex.load(self.saved)
        self.assertEqual(index.search(self.encoder, "blue"), loaded.search(self.encoder, "blue"))

    def test_only_new_and_changed_files_are_processed(self):
        index, _ = build_index(self.encoder, self.folder)
        Image.new("RGB", (300, 300), "green").save(self.folder / "one.png")   # changed
        Image.new("RGB", (50, 50), "yellow").save(self.folder / "three.png")  # new
        (self.folder / "sub" / "تصویر 2.jpg").unlink()                        # deleted
        index, summary = build_index(self.encoder, self.folder, old=index)
        self.assertEqual([Path(p).name for p in index.paths], ["one.png", "three.png"])
        self.assertEqual((summary["new"], summary["reused"]), (2, 0))
        _, summary = build_index(self.encoder, self.folder, old=index)
        self.assertEqual((summary["new"], summary["reused"]), (0, 2))

    def test_damaged_files_are_skipped(self):
        (self.folder / "broken.jpg").write_bytes(b"this is not an image")
        index, summary = build_index(self.encoder, self.folder)
        self.assertEqual(len(index.paths), 2)
        self.assertEqual(len(summary["skipped"]), 1)

    def test_empty_folder(self):
        (self.folder / "empty").mkdir()
        index, _ = build_index(self.encoder, self.folder / "empty")
        self.assertEqual(index.search(self.encoder, "anything"), [])


if __name__ == "__main__":
    unittest.main()
