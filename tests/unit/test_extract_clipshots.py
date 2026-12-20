"""Small synthetic fixtures; no real dataset or GPU required."""
import gzip
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[2] / "scripts/dataset/extract_clipshots.py"
spec = importlib.util.spec_from_file_location("extract_clipshots", MODULE)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)


def record(split, name, size):
    archive = "./ClipShots/videos/{}/{}".format(split, name)
    return {
        "split": split, "filename": name, "archive_path": archive,
        "key": archive[2:], "relative_path": "videos/{}/{}".format(split, name),
        "size_bytes": size, "extraction_eligible": size > 0,
        "status": "NONEMPTY_UNVERIFIED" if size else "ZERO_BYTE"
    }


def tar_fixture(entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, payload in entries:
            member = tarfile.TarInfo(name)
            if payload is None:
                member.type = tarfile.SYMTYPE
                member.linkname = "/outside"
                archive.addfile(member)
            else:
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
    return stream.getvalue()


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.records = [record("train", "a.mp4", 3),
                        record("only_gradual", "b.mp4", 2),
                        record("test", "c.mp4", 4),
                        record("train", "empty.mp4", 0)]
        self.payloads = [(r["archive_path"], data) for r, data in
                         zip(self.records, (b"abc", b"de", b"fghi", b""))]
        self.data = tar_fixture([("./ClipShots/.git/config", b"ignore")] + self.payloads)
        self.annotations = {
            split: json.dumps({r["filename"]: {} for r in self.records
                               if r["split"] == split}).encode()
            for split in extractor.SPLITS
        }

    def tearDown(self):
        self.temp.cleanup()

    def run_stream(self, data=None):
        return extractor.extract_stream(io.BytesIO(self.data if data is None else data),
                                        self.root, self.records)

    def plan_files(self, records=None, annotations=None):
        mapping = self.root / "mapping.jsonl"
        sources = self.root / "sources.json"
        mapping_data = extractor.jsonl_bytes(self.records if records is None else records)
        source_rows = {}
        for split, data in (self.annotations if annotations is None else annotations).items():
            path = self.root / (split + ".json")
            path.write_bytes(data)
            source_rows[split] = {"path": str(path),
                                  "sha256": extractor.sha_bytes(data),
                                  "video_count": len(json.loads(data))}
        sources_data = json.dumps(source_rows).encode()
        mapping.write_bytes(mapping_data)
        sources.write_bytes(sources_data)
        return mapping, extractor.sha_bytes(mapping_data), sources, extractor.sha_bytes(sources_data)

    def test_selective_extract_and_skip_empty(self):
        receipts = self.run_stream()
        self.assertEqual(len(receipts), 3)
        self.assertFalse((self.root / "videos/train/empty.mp4").exists())
        self.assertFalse((self.root / ".git").exists())
        for row, (_, data) in zip(receipts, self.payloads):
            self.assertEqual((self.root / row["relative_path"]).read_bytes(), data)
            self.assertEqual(row["sha256"], extractor.sha_bytes(data))

    def test_resume_existing_matches(self):
        self.run_stream()
        second = self.run_stream()
        self.assertTrue(all(r["result"] == "VERIFIED_EXISTING" for r in second))

    def test_existing_same_size_corruption_not_overwritten(self):
        self.run_stream()
        target = self.root / "videos/train/a.mp4"
        target.write_bytes(b"xyz")
        with self.assertRaisesRegex(ValueError, "content differs"):
            self.run_stream()
        self.assertEqual(target.read_bytes(), b"xyz")

    def test_wrong_archive_member_size(self):
        bad = [(self.records[0]["archive_path"], b"ab")]
        with self.assertRaisesRegex(ValueError, "type/size mismatch"):
            self.run_stream(tar_fixture(bad))
        self.assertFalse((self.root / "videos/train/a.mp4").exists())

    def test_duplicate_archive_member(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_stream(tar_fixture(self.payloads + [self.payloads[0]]))

    def test_missing_archive_member(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.run_stream(tar_fixture(self.payloads[:-1]))

    def test_unexpected_video(self):
        with self.assertRaisesRegex(ValueError, "Unexpected video"):
            self.run_stream(tar_fixture(self.payloads + [
                ("./ClipShots/videos/test/unlisted.mp4", b"x")]))

    def test_symlink_archive_member_rejected(self):
        with self.assertRaisesRegex(ValueError, "type/size mismatch"):
            self.run_stream(tar_fixture([(self.records[0]["archive_path"], None)]))

    def test_path_escape_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
            self.run_stream(tar_fixture([("../outside.mp4", b"abc")]))

    def test_truncated_store_does_not_publish(self):
        destination = self.root / "short.mp4"
        with self.assertRaisesRegex(ValueError, "Truncated"):
            extractor.store_stream(io.BytesIO(b"x"), destination, 2)
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob("*.partial-*")))

    def test_destination_symlink_rejected(self):
        target = self.root / "destination.mp4"
        outside = self.root / "outside"
        outside.write_bytes(b"safe")
        target.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Not a regular file"):
            extractor.store_stream(io.BytesIO(b"new!"), target, 4)
        self.assertEqual(outside.read_bytes(), b"safe")

    def test_readonly_plan_has_no_writes(self):
        before = list(self.root.iterdir())
        plan = extractor.inspect_targets(self.root, self.records, self.annotations)
        self.assertEqual(plan["existing_videos"], 0)
        self.assertEqual(plan["remaining_bytes"], 9 + sum(map(len, self.annotations.values())))
        self.assertEqual(list(self.root.iterdir()), before)

    def test_excluded_target_present_rejected(self):
        path = self.root / "videos/train/empty.mp4"
        path.parent.mkdir(parents=True)
        path.touch()
        with self.assertRaisesRegex(ValueError, "Unexpected existing video entry"):
            extractor.inspect_targets(self.root, self.records, self.annotations)

    def test_directory_symlink_rejected(self):
        (self.root / "videos").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Not a real directory"):
            extractor.inspect_targets(self.root, self.records, self.annotations)

    def test_stale_partial_reported_not_deleted(self):
        p = self.root / "videos/train/.a.mp4.partial-old"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"partial")
        plan = extractor.inspect_targets(self.root, self.records, self.annotations)
        self.assertIn(str(p), plan["stale_partial_files"])
        self.assertTrue(p.exists())

    def test_pinned_mapping_and_sources(self):
        records, annotations = extractor.load_plan(*self.plan_files())
        self.assertEqual(len(records), 4)
        self.assertEqual(annotations, self.annotations)

    def test_wrong_mapping_digest(self):
        mapping, _, sources, source_digest = self.plan_files()
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            extractor.load_plan(mapping, "0" * 64, sources, source_digest)

    def test_mapping_destination_escape_rejected(self):
        bad = [dict(r) for r in self.records]
        bad[0]["relative_path"] = "../outside.mp4"
        with self.assertRaisesRegex(ValueError, "Invalid archive/destination"):
            extractor.load_plan(*self.plan_files(records=bad))

    def test_annotation_mapping_mismatch(self):
        changed = dict(self.annotations, train=b'{"different.mp4": {}}')
        with self.assertRaisesRegex(ValueError, "Annotation/mapping mismatch"):
            extractor.load_plan(*self.plan_files(annotations=changed))

    def test_split_gzip_stream(self):
        compressed = gzip.compress(self.data)
        n = len(compressed) // 3
        parts = [self.root / str(i) for i in range(3)]
        for p, chunk in zip(parts, (compressed[:n], compressed[n:2*n], compressed[2*n:])):
            p.write_bytes(chunk)
        receipts = extractor.stream_archives(parts, self.root, self.records)
        self.assertEqual(len(receipts), 3)

    def test_corrupt_gzip_stream_fails(self):
        compressed = bytearray(gzip.compress(self.data))
        compressed[-8] ^= 0xFF
        part = self.root / "bad.gz"
        part.write_bytes(compressed)
        with self.assertRaisesRegex(ValueError, "Archive stream failed"):
            extractor.stream_archives([part], self.root, self.records)


if __name__ == "__main__":
    unittest.main()
