#!/usr/bin/env python3
"""Selective, streaming extraction of a verified ClipShots inventory.

Default mode is a read-only plan. --execute permits writes to dataset-root.
Only the pinned archive mapping is extracted; no tar extraction APIs are used.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

SPLITS = ("train", "only_gradual", "test")
PARTS = (("ClipShots-a", 18874368000), ("ClipShots-b", 18874368000),
         ("ClipShots-c", 10555027769))
CHUNK = 1024 * 1024
RESERVE = 1024 ** 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, digest):
    data = path.read_bytes()
    require(sha_bytes(data) == digest, "Checksum mismatch: {}".format(path))
    return data


def present(path):
    return os.path.lexists(str(path))


def regular(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), "Not a regular file: {}".format(path))
    return info


def directory(path, create=False):
    if not present(path):
        if not create:
            return False
        path.mkdir()
    require(stat.S_ISDIR(path.lstat().st_mode),
            "Not a real directory: {}".format(path))
    return True


def child_dirs(root, parts, create=False):
    path = root
    for part in parts:
        path = path / part
        if not directory(path, create):
            break
    return path


def archive_key(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts,
            "Unsafe archive path: {}".format(name))
    return str(p)


def valid_filename(name):
    return (isinstance(name, str) and name not in ("", ".", "..")
            and "/" not in name and "\\" not in name and "\x00" not in name
            and name.lower().endswith(".mp4"))


def load_plan(mapping_path, mapping_sha, sources_path, sources_sha):
    mapping_data = read_pinned(mapping_path, mapping_sha)
    sources_data = read_pinned(sources_path, sources_sha)
    sources = json.loads(sources_data)
    require(isinstance(sources, dict) and set(sources) == set(SPLITS),
            "Unexpected annotation sources")
    records, seen_names, seen_paths = [], set(), set()
    for line in mapping_data.splitlines():
        row = json.loads(line)
        split, name = row["split"], row["filename"]
        size, eligible = row["size_bytes"], row["extraction_eligible"]
        require(split in SPLITS and valid_filename(name), "Invalid split/filename")
        require(type(size) is int and size >= 0, "Invalid size for " + name)
        require(type(eligible) is bool and eligible == (size > 0),
                "Inconsistent eligibility: " + name)
        require(row["status"] == ("NONEMPTY_UNVERIFIED" if eligible else "ZERO_BYTE"),
                "Inconsistent status: " + name)
        key = archive_key(row["archive_path"])
        expected_key = "ClipShots/videos/{}/{}".format(split, name)
        relative = "videos/{}/{}".format(split, name)
        require(key == expected_key and row["relative_path"] == relative,
                "Invalid archive/destination mapping: " + name)
        require(name not in seen_names and key not in seen_paths,
                "Duplicate mapping: " + name)
        seen_names.add(name)
        seen_paths.add(key)
        records.append(dict(row, key=key))
    annotation_bytes = {}
    for split in SPLITS:
        source = sources[split]
        data = read_pinned(Path(source["path"]), source["sha256"])
        labels = json.loads(data)
        names = {row["filename"] for row in records if row["split"] == split}
        require(isinstance(labels, dict) and set(labels) == names and
                type(source["video_count"]) is int and len(names) == source["video_count"],
                "Annotation/mapping mismatch: " + split)
        annotation_bytes[split] = data
    require(bool(records), "Empty extraction mapping")
    return records, annotation_bytes


def hash_file(path):
    regular(path)
    digest, total = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
            total += len(chunk)
    return total, digest.hexdigest()


def store_stream(stream, target, expected_size):
    """Write only new targets; compare existing targets with incoming bytes."""
    existing = present(target)
    if existing:
        require(regular(target).st_size == expected_size,
                "Existing file has unexpected size: {}".format(target))
    digest, total, temp = hashlib.sha256(), 0, None
    try:
        # Temporary file is adjacent to final target, so publication is an
        # atomic, no-overwrite hard link on the same filesystem.
        if not existing:
            handle = tempfile.NamedTemporaryFile(mode="wb", delete=False,
                        dir=str(target.parent), prefix="." + target.name + ".partial-")
            temp = Path(handle.name)
            with handle:
                for chunk in iter(lambda: stream.read(CHUNK), b""):
                    total += len(chunk)
                    require(total <= expected_size, "Oversize payload: " + str(target))
                    digest.update(chunk)
                    handle.write(chunk)
                require(total == expected_size, "Truncated payload: " + str(target))
                handle.flush()
                os.fsync(handle.fileno())
            require(regular(temp).st_size == expected_size, "Temporary file size mismatch")
            os.link(str(temp), str(target))  # fails if target already exists
            result = "EXTRACTED"
        else:
            for chunk in iter(lambda: stream.read(CHUNK), b""):
                total += len(chunk)
                require(total <= expected_size, "Oversize payload: " + str(target))
                digest.update(chunk)
            require(total == expected_size, "Truncated payload: " + str(target))
            size, current_sha = hash_file(target)
            require(size == total and current_sha == digest.hexdigest(),
                    "Existing file content differs; do not overwrite: " + str(target))
            result = "VERIFIED_EXISTING"
        return dict(size_bytes=total, sha256=digest.hexdigest(), result=result)
    finally:
        if temp is not None and present(temp):
            temp.unlink()


def inspect_targets(root, records, annotations):
    require(directory(root), "Dataset root must already exist")
    eligible = {row["relative_path"]: row for row in records
                if row["extraction_eligible"]}
    remaining, existing, stale = 0, 0, []
    video_root = root / "videos"
    if directory(video_root):
        for split_dir in video_root.iterdir():
            require(split_dir.name in SPLITS and directory(split_dir),
                    "Unexpected entry in video root: " + str(split_dir))
            for file in split_dir.iterdir():
                relative = file.relative_to(root).as_posix()
                regular(file)
                if relative not in eligible:
                    if file.name.startswith(".") and ".partial-" in file.name:
                        stale.append(str(file))
                    else:
                        raise ValueError("Unexpected existing video entry: " + relative)
    for row in records:
        target = root / row["relative_path"]
        if present(target):
            require(row["extraction_eligible"], "Excluded video already exists: " + str(target))
            require(regular(target).st_size == row["size_bytes"],
                    "Existing file size mismatch: " + str(target))
            existing += 1
        elif row["extraction_eligible"]:
            remaining += row["size_bytes"]
    for folder in ("annotations", "manifests"):
        directory(root / folder)
    for split, data in annotations.items():
        target = root / "annotations" / (split + ".json")
        if present(target):
            size, digest = hash_file(target)
            require(size == len(data) and digest == sha_bytes(data),
                    "Existing annotation differs: " + str(target))
        else:
            remaining += len(data)
    free = shutil.disk_usage(str(root)).free
    require(free >= remaining + RESERVE,
            "Insufficient shared filesystem space including reserve")
    return {"remaining_bytes": remaining, "existing_videos": existing,
            "free_bytes_shared": free, "stale_partial_files": stale}


def extract_stream(stream, root, records):
    """Read an uncompressed tar stream. Never call tar.extract/extractall."""
    expected = {row["key"]: row for row in records}
    seen, extracted = set(), []
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            # Even extra or special entries are never extracted.
            if not member.name.lower().endswith(".mp4"):
                continue
            key = archive_key(member.name)
            require(key in expected, "Unexpected video archive member: " + key)
            require(key not in seen, "Duplicate video archive member: " + key)
            seen.add(key)
            row = expected[key]
            require(member.isfile() and member.size == row["size_bytes"],
                    "Archive member type/size mismatch: " + key)
            if not row["extraction_eligible"]:
                continue
            parent = child_dirs(root, ("videos", row["split"]), create=True)
            target = parent / row["filename"]
            source = archive.extractfile(member)
            require(source is not None, "Cannot read archive member: " + key)
            with source:
                receipt = store_stream(source, target, row["size_bytes"])
            extracted.append({
                "split": row["split"], "filename": row["filename"],
                "archive_path": row["archive_path"],
                "relative_path": row["relative_path"],
                "size_bytes": receipt["size_bytes"], "sha256": receipt["sha256"],
                "result": receipt["result"]
            })
            if len(extracted) % 500 == 0:
                print("Verified/extracted {} videos".format(len(extracted)), flush=True)
    require(seen == set(expected),
            "Missing archive members: " + str(sorted(set(expected) - seen)[:10]))
    # Drain to EOF so decompression can finish/verify gzip CRC.
    while stream.read(CHUNK):
        pass
    return extracted


def stream_archives(parts, root, records):
    cat = subprocess.Popen(["cat"] + [str(p) for p in parts], stdout=subprocess.PIPE)
    gzip_proc = None
    try:
        gzip_proc = subprocess.Popen(["gzip", "-dc"], stdin=cat.stdout, stdout=subprocess.PIPE)
        cat.stdout.close()
        with gzip_proc.stdout:
            receipts = extract_stream(gzip_proc.stdout, root, records)
        gz_code = gzip_proc.wait()
        cat_code = cat.wait()
        require(gz_code == 0 and cat_code == 0,
                "Archive stream failed (cat={}, gzip={})".format(cat_code, gz_code))
        return receipts
    finally:
        for proc in (gzip_proc, cat):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait()


def part_metadata(archive_dir):
    parts, metadata = [], []
    for name, size in PARTS:
        path = archive_dir / name
        info = regular(path)
        require(info.st_size == size, "Archive part size mismatch: " + str(path))
        require(os.access(str(path), os.R_OK), "Unreadable archive part: " + str(path))
        parts.append(path)
        metadata.append({"filename": name, "size_bytes": info.st_size,
                         "mtime_ns": info.st_mtime_ns})
    return parts, metadata


def jsonl_bytes(rows):
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()


def save_bytes(data, target):
    return store_stream(io.BytesIO(data), target, len(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--mapping-sha256", required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--sources-sha256", required=True)
    parser.add_argument("--execute", action="store_true",
                        help="Perform extraction; default is read-only planning")
    args = parser.parse_args()
    root = args.dataset_root.absolute()
    parts, initial_parts = part_metadata(args.archive_dir)
    records, annotations = load_plan(args.mapping, args.mapping_sha256,
                                     args.sources, args.sources_sha256)
    print("Annotation matches:", len(records))
    expected = [r for r in records if r["extraction_eligible"]]
    print("Extraction candidates:", len(expected))
    print("Excluded zero-byte entries:", len(records) - len(expected))
    print("Candidate video bytes:", sum(r["size_bytes"] for r in expected))
    plan = inspect_targets(root, records, annotations)
    print(json.dumps(plan, indent=2, sort_keys=True))
    print("Personal quota is not verified by shared free-space check.")
    if not args.execute:
        print("PASS: read-only extraction plan validated; no files written.")
        return
    receipts = stream_archives(parts, root, records)
    require(part_metadata(args.archive_dir)[1] == initial_parts,
            "Archive part metadata changed during extraction")
    require(len(receipts) == len(expected), "Receipt count mismatch")
    counts = Counter(row["result"] for row in receipts)
    # Check that existing and new targets form precisely the eligible set.
    final_state = inspect_targets(root, records, annotations)
    require(final_state["existing_videos"] == len(expected), "Physical video count mismatch")
    annotation_dir = child_dirs(root, ("annotations",), create=True)
    for split in SPLITS:
        save_bytes(annotations[split], annotation_dir / (split + ".json"))
    manifest_dir = child_dirs(root, ("manifests",), create=True)
    stable = [{key: value for key, value in row.items() if key != "result"}
              for row in sorted(receipts, key=lambda row: row["relative_path"])]
    payload = jsonl_bytes(stable)
    manifest_path = manifest_dir / "extracted_videos.jsonl"
    provenance = {
        "mapping_sha256": args.mapping_sha256,
        "annotation_sources_sha256": args.sources_sha256,
        "archive_parts": initial_parts,
        "extracted_manifest_sha256": sha_bytes(payload),
        "annotation_matches": len(records),
        "eligible_videos": len(expected),
        "excluded_zero_byte": len(records) - len(expected)
    }
    # Publish provenance first; manifest last is the completion marker.
    save_bytes((json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode(),
               manifest_dir / "extraction_provenance.json")
    save_bytes(payload, manifest_path)
    print("Newly extracted:", counts["EXTRACTED"])
    print("Existing verified against archive:", counts["VERIFIED_EXISTING"])
    print("Manifest:", manifest_path)
    print("Manifest SHA256:", sha_bytes(payload))
    print("PASS: selective extraction completed; video decoding not yet validated.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError) as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
