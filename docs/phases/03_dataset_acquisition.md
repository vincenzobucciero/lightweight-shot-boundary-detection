# Phase 03 — Dataset Acquisition

**Project:** Lightweight Shot Boundary Detection  
**Author:** Vincenzo Bucciero — Università degli Studi di Napoli Parthenope  
**Execution dates:** 2026-12-19 to 2026-12-20  
**Repository:** `lightweight-shot-boundary-detection` (branch `main`)  
**Starting checkpoint:** `1cc2932` — Complete Phase 02 state of the art and preliminary architecture study  
**Status:** Acquisition, physical integrity checks, multimedia validation and manifest consolidation completed with one documented source-file anomaly; report import and Git closure pending

## 1. Objective and scope

The objective of this phase was to prepare the complete locally available ClipShots dataset for the new original shot boundary detection (SBD) implementation. The previous project evaluated a selected subset of 30 test videos. The new project targets the entire local annotation inventory, including all 500 test videos, while preserving the original repository and avoiding unnecessary downloads, archive duplication or storage of decoded frames.

The acquisition was deliberately separated from annotation analysis, model design, training and evaluation. Its deliverables are the verified physical video collection, original annotation copies, a versionable selective extraction implementation, metadata and decoding records, and a consolidated dataset manifest with explicit availability information.

The project author authorized dataset preparation before receiving instructor approval. This is a scoped exception to the preceding instructor-approval gate (D044), not evidence that the instructor has approved the project. The exception should be recorded in the decision register at closure. The personal storage allowance was assumed sufficient by the author, but not verified by a quota report or written cluster policy. No model implementation, training, ablation or benchmark was performed.

## 2. Starting evidence, storage and infrastructure (03.1–03.2)

The acquisition reused the three archive segments in the previous project's data directory:

```text
$HOME/projects/shot-boundary-detection/data/raw/clipshots/
    ClipShots-a
    ClipShots-b
    ClipShots-c
```

All three files were present with owner read/write permissions and matching byte sizes from Phase 00.

| Archive segment | Bytes | Recorded modification time (CET) |
| --- | ---: | --- |
| ClipShots-a | 18,874,368,000 | 2021-11-08 20:14:26 |
| ClipShots-b | 18,874,368,000 | 2021-11-08 22:44:34 |
| ClipShots-c | 10,555,027,769 | 2021-11-09 00:09:08 |
| **Total** | **48,303,763,769** | — |

The combined compressed size is approximately 48.30 GB (44.99 GiB). The first segment starts with the gzip signature `1f 8b 08`. The middle segment was heuristically misidentified by the `file` command as a DOS COM executable, while the last was classified as data. These are fragments of a combined compressed stream, not independently executable or independently valid gzip files. They were never executed.

The destination directory `$HOME/datasets` was readable, writable and accessible to the project author. The `df -hT` output reported an NFSv4 home filesystem with 77T total and 58T free; inode availability was approximately 1.5 billion. These are shared filesystem statistics. The `quota -s` command produced no output; this does not establish an unlimited personal quota.

The chosen destination was `$HOME/datasets/clipshots`, external to both Git repositories. The extraction dry run reported 63,359,668,977,664 free shared bytes and 49,238,238,279 bytes required for new video and annotation payloads. The extractor also reserved 1 GiB of shared-space headroom. It cannot establish the user's actual quota. The full extraction subsequently completed successfully without a reported storage failure.

All substantial data reads, archive scans, extraction and multimedia validation were executed as CPU jobs under Slurm, primarily in the `low-wn` partition. No GPU was requested for these operations because archive I/O, checksums and reference software decoding are CPU activities. GPU acceleration remains the intended approach for neural training and inference, subject to later environment and protocol validation.

## 3. Combined archive integrity and inventory (03.3–03.4)

### 3.1 Gzip integrity verification

Job **36087** (wn01.e4.cluster, December 19) streamed the parts in order into `gzip -t`, with Bash pipeline failure propagation enabled.

```bash
cat "$ARCHIVE_DIR/ClipShots-a" "$ARCHIVE_DIR/ClipShots-b" "$ARCHIVE_DIR/ClipShots-c" | gzip -t
```

The check completed in 318 seconds (5 minutes 18 seconds) with a successful CRC/integrity result for the combined gzip stream. No complete concatenated archive was written and no video was extracted.

This verifies the integrity of the compressed stream as read during the job. The source parts were checked by size and metadata, not against independent published per-part SHA-256 values; no such values were established during this phase.

### 3.2 Complete archive inventory

Job **36088** (wn01.e4.cluster, December 19) streamed the decompressed tar data into Python's `tarfile` reader without extracting file contents. A JSONL inventory recorded each member's path, basename, type, size, extension and unsafe-path flag. The job completed in 347 seconds.

| Inventory measure | Observed value |
| --- | ---: |
| Archive members | 6,072 |
| Regular files | 5,998 |
| Directories | 74 |
| MP4 files | 5,917 |
| Other regular files | 81 |
| Duplicate member paths | 0 |
| Duplicated basenames across all regular files | 2 distinct names |
| Duplicated video basenames | 0 |
| Unsafe paths detected | 0 |
| Special members detected | 0 |
| Regular-file payload bytes | 49,239,620,143 |
| Video payload bytes | 49,235,441,480 |

The archive has one top-level directory, `ClipShots`, and includes a repository's `.git` directory and other supporting files. These are not required for the video dataset. Selective extraction was chosen rather than extracting the entire archive blindly.

Video directory membership:

| Archive directory | Video entries |
| --- | ---: |
| ClipShots/videos/train | 3,657 |
| ClipShots/videos/only_gradual | 1,760 |
| ClipShots/videos/test | 500 |
| **Total** | **5,917** |

The inventory was written to `audit/archive_inventory_36088.jsonl` relative to the dataset root. It contains 6,072 records and has SHA-256:

`54b4eb198e218d791abe395dc83b71f90d392f2183a142e195111016bedc2de5`

## 4. Exact correspondence with annotations (03.5)

The original JSON annotation sources reside in the previous project's local copy of ClipShots, under `external/ClipShots/annotations/`. They were used as the release-specific comparison reference, rather than assuming that the published paper's aggregate statistics match the local release.

| Annotation file | Entries | SHA-256 |
| --- | ---: | --- |
| train.json | 3,657 | `5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0` |
| only_gradual.json | 1,760 | `e53ca4911a8d773b9b760415f0a12455f0792e249126a7dd04bde56b36beaa53` |
| test.json | 500 | `8fc882eef50ef769ce210ae7e2d0de51fc1a9b6348ec487df5b573815c5dee76` |

The previous Phase 00 check had already established agreement with the associated official filename lists. In this phase, the complete JSON key sets were compared against the MP4 basenames in their corresponding archive split directories. There were no missing or extra names and no exact filename overlap between splits.

### 4.1 Source anomaly discovered

The initial comparison required every known video member to have positive size and failed on one source member:

```text
./ClipShots/videos/train/5186782609.mp4
size_bytes = 0
```

A targeted diagnostic verified that there was exactly one zero-byte MP4, with no unexpected video path structure, unsafe video paths or duplicated video basenames. The failure was therefore attributable to a real source-data anomaly rather than an extraction error.

The comparison was revised to distinguish the presence of a member from its eligibility for extraction. The empty MP4 was retained in the mapping and anomaly record, but was not extracted or treated as a valid video. No replacement was fabricated, no label was changed, and no recovery from an external video service was attempted. Any future recovery would require separate provenance, verification and an explicit dataset release revision.

### 4.2 Coverage after anomaly handling

| Original split | Annotation entries | Matching archive names | Nonempty extraction candidates | Zero-byte entries |
| --- | ---: | ---: | ---: | ---: |
| train | 3,657 | 3,657 | 3,656 | 1 |
| only_gradual | 1,760 | 1,760 | 1,760 | 0 |
| test | 500 | 500 | 500 | 0 |
| **Total** | **5,917** | **5,917** | **5,916** | **1** |

Filename-level archive coverage is 100%. The physically usable candidate fraction is 5,916/5,917 (approximately 99.9831%) before decoding validation. All 500 test members are nonempty. Equal filename sets do not establish content-level disjointness between videos; that remains a dataset-analysis concern.

Three records were generated in the external audit directory:

- `annotation_archive_mapping_36088.jsonl`: all 5,917 expected video identities, their exact archive paths, relative target paths, sizes, eligibility and pre-extraction statuses.
- `annotation_sources_36088.json`: the recorded original annotation paths, counts and digests.
- `archive_anomalies_36088.jsonl`: the one excluded zero-byte member.

The eligibility statuses were `NONEMPTY_UNVERIFIED` and `ZERO_BYTE`. The former represented a candidate for extraction, not a confirmed decodable video or valid training example.

## 5. Extraction design and implementation (03.6–03.7)

The selected data layout separates original annotations, videos, consolidated manifests and detailed audit evidence:

```text
$HOME/datasets/clipshots/
  annotations/
    train.json
    only_gradual.json
    test.json
  videos/
    train/
    only_gradual/
    test/
  manifests/
    extracted_videos.jsonl
    extraction_provenance.json
    dataset_manifest.jsonl
    dataset_manifest_provenance.json
  audit/
    archive and annotation inventories
    source anomaly records
    extraction and physical-validation logs
    metadata and decoding records
    decoding progress record
```

### 5.1 Original extraction software

The following new repository files were implemented:

| Path | Purpose |
| --- | --- |
| `scripts/dataset/extract_clipshots.py` | Selective streaming extraction and integrity receipts |
| `tests/unit/test_extract_clipshots.py` | Synthetic extraction and failure-path tests |
| `slurm/preprocessing/extract_clipshots.sbatch` | Scheduler-managed extraction wrapper |
| `scripts/dataset/probe_clipshots.py` | Metadata validation |
| `scripts/dataset/decode_clipshots.py` | Complete strict decoding validation |
| `scripts/dataset/build_clipshots_manifest.py` | Release-specific consolidated dataset manifest builder |

The first three files were delivered in a verified ZIP package for transfer into the repository. The archive was not itself intended to be tracked as source code. The additional validation and manifest-building scripts were subsequently created in the repository and executed against the real collection.

The extractor is a project-specific implementation using Python standard-library facilities and the installed `cat` and `gzip` executables. It does not use unrestricted `tar.extractall`. In particular, it:

1. Verifies the pinned mapping and source-provenance checksums and the original JSON annotation bytes.
2. Checks the three source archive sizes, regular-file status and readability.
3. Requires the split and basename to correspond to the canonical destination and checks that all expected mapping keys are unique and valid.
4. Offers a default read-only planning mode; physical writes require an explicit `--execute` argument.
5. Streams the archive and selects only matched nonempty MP4 members, verifying their types and sizes. The empty expected member is accounted for but not written.
6. Uses adjacent temporary files, verifies payload lengths, calculates SHA-256, flushes data and publishes new destinations with a no-overwrite hard link.
7. For an existing destination, verifies the content against the incoming archive bytes instead of overwriting it merely because its size matches.
8. Waits for the streaming decompression processes and checks their exit statuses; it checks source part size and modification metadata again after the scan.
9. Preserves the three annotation files byte for byte and creates an extraction manifest only after the video set is complete.
10. Reports leftover partial files; it does not silently delete existing artifacts.

The extraction can be resumed by re-streaming the source archive and verifying completed targets. Because gzip/tar is sequential, this resume strategy avoids rewriting correct output files but does not avoid reading the compressed stream again. The controlled use of a single extraction job and project-owned destination directories is assumed; the implementation is not presented as a general concurrent or adversarial filesystem security framework.

### 5.2 Synthetic tests and cluster validation

The extractor's 21 synthetic unit tests passed in the preparation environment and again on the university cluster, with temporary test files located on the designated NFS audit directory. The cluster test run took 0.085 seconds.

The tests cover:

- Selective extraction, correct content hashing and exclusion of empty members.
- Existing-file reuse and detection of same-size content corruption without overwriting.
- Missing, duplicated, unexpected and incorrectly sized archive members.
- Unsafe member paths and archive/destination symbolic links.
- Truncated temporary writes and non-publication of incomplete destinations.
- Pinned mapping/source validation and inconsistent annotation membership.
- Read-only planning and reporting of stale partial files.
- Split gzip processing and failure on a deliberately corrupted gzip CRC.

The gzip CRC error emitted during the corruption test was expected; the test passed by observing failure. The scheduler script passed Bash syntax checking. The dry run using the real annotation and archive manifests also passed with zero existing videos and no stale partial files.

The extraction software digests recorded before job submission are:

| File | SHA-256 |
| --- | --- |
| scripts/dataset/extract_clipshots.py | `368c9bef9385eb0ee53cab51f168ae86c236eee521f25a3c8e0fd34c21f2927e` |
| tests/unit/test_extract_clipshots.py | `4449a1c3a129571af3ff0a80410767a3cd38b98ccf59d795e4d243362fb1e049` |
| slurm/preprocessing/extract_clipshots.sbatch | `3bfc0b8808905fb6682c66a8f9699ebefeb3a0570169acca3893d81079609fde` |

These 21 tests specifically concern the extractor. The metadata, decoding and consolidation scripts were validated by successful execution on the full real collection; a separate dedicated unit-test suite for those three scripts was not created in this phase.

## 6. Full selective extraction and physical validation (03.8–03.9.1)

### 6.1 Extraction job

Job **36094**, submitted December 19, ran the extraction implementation with two CPUs, 2 GB requested memory, a two-hour time limit and no GPU. The job completed in 516 seconds (8 minutes 36 seconds).

| Extraction result | Observed value |
| --- | ---: |
| Newly extracted videos | 5,916 |
| Existing files verified against archive | 0 |
| Excluded zero-byte entries | 1 |
| Candidate / extracted video bytes | 49,235,441,480 |
| Extraction errors reported | 0 |

The original archive remained in the previous project and the selected videos were written directly to the external dataset directory. No additional full concatenated archive was created. Original annotation JSON files were copied byte for byte.

The extraction generated `manifests/extracted_videos.jsonl` (5,916 records) and `manifests/extraction_provenance.json`. The extracted manifest SHA-256 is:

`7a8e6fe1e4e20f93b5ab7cf72c5fc45b737da320031cd121ad7745a9838acfe8`

The extraction log explicitly states that decoding had not yet been validated. A successful extraction is not equivalent to a valid multimedia stream.

### 6.2 Independent physical validation

Job **36095** (wn01.e4.cluster, December 19) carried out an independent physical-file scan and content hash verification, using one CPU and 2 GB requested memory. It completed in 233 seconds (3 minutes 53 seconds).

The job verified the input manifest checksums, compared eligible mapping entries with extraction receipts, compared the actual split-directory file inventory with the receipt set, independently read each extracted video to verify its size and SHA-256, and checked all three copied annotation digests.

| Physical result | Observed value |
| --- | ---: |
| Train videos verified | 3,656 |
| Only gradual videos verified | 1,760 |
| Test videos verified | 500 |
| **Total videos independently hashed** | **5,916** |
| Bytes verified | 49,235,441,480 |
| Missing eligible videos | 0 |
| Unexpected files in verified split directories | 0 |
| Video checksum mismatches | 0 |
| Original annotation copies matching source checksums | 3/3 |

The one excluded zero-byte member remains documented separately and is not included in the 5,916 eligible expected files. All extracted files match their extraction receipts at the point of physical validation.

## 7. Multimedia validation (03.9.2–03.9.3)

The previously available `sbd-ml` Micromamba environment was reused without installing or modifying software:

- Python 3.10.22 (conda-forge).
- FFprobe 9.0.2.
- FFmpeg 9.0.2.

The existing environment is a data-validation toolchain, not the finalized training or neural-inference environment. This phase did not establish PyTorch or TensorFlow GPU compatibility or freeze a new dependency environment.

### 7.1 Metadata verification

The metadata script `scripts/dataset/probe_clipshots.py` checks the extracted-manifest SHA-256 and exact expected split counts before processing. It checks each file's presence, regular-file type and size, selects the first substantive video stream using `V:0`, invokes FFprobe with a bounded timeout and captures JSON stream/container metadata. It records individual failure statuses rather than deleting videos.

Job **36265** (wn01.e4.cluster, December 20) used four CPUs, four Python worker threads, each running at most one FFprobe process, 4 GB requested memory and a one-hour time limit. FFprobe was limited to one decoding thread per invocation. The job completed in 107 seconds.

| Metadata result | Observed value |
| --- | ---: |
| Videos processed | 5,916 |
| METADATA_OK | 5,916 |
| Metadata anomalies | 0 |
| H.264 video streams | 5,916 |

Most frequent native resolutions from the audit:

| Resolution (W × H) | Videos |
| --- | ---: |
| 128 × 128 | 3,138 |
| 480 × 480 | 391 |
| 510 × 288 | 373 |
| 320 × 240 | 298 |
| 426 × 240 | 260 |
| 384 × 288 | 253 |
| 640 × 360 | 100 |
| 480 × 288 | 88 |
| 480 × 854 | 86 |
| 512 × 288 | 80 |
| 852 × 480 | 57 |
| 508 × 288 | 57 |
| 480 × 852 | 55 |
| 854 × 480 | 50 |
| 432 × 288 | 45 |

The 128 × 128 resolution accounts for approximately 53.04% of available videos. These aggregate statistics characterize data heterogeneity, not the final input-resolution selection or a claim that one resize policy is better. The preprocessing policy will be motivated and selected using development data only. No test-set labels or metrics were used to select model hyperparameters.

The metadata manifest `audit/video_metadata_36265.jsonl` records 5,916 metadata results and has SHA-256:

`27b2c61cfa7711318b273c2ee12db988a4a95c54bb74172bf9f7f56f509653a6`

### 7.2 Complete strict decoding

Metadata readability is not proof that all frames can be decoded. Therefore, a second script, `scripts/dataset/decode_clipshots.py`, decoded every selected video stream from beginning to end with FFmpeg using a null output. No decoded frame images were saved.

The validated metadata manifest was pinned by SHA-256. Per-video identity, expected size and stream index were used to submit decoding operations. The strict decoding policy uses `-xerror` and `-err_detect explode`, one decoder thread, one output thread, explicit stream mapping, no audio/subtitles/data streams, and passthrough frame-rate handling (`-fps_mode passthrough`). FFmpeg progress output was parsed to check a successful end marker and a positive frame count; the script also checks for reported duplicated or dropped frames. An individual 900-second timeout prevents indefinite processing of a problematic file.

Representative decoding operation:

```text
ffmpeg -hide_banner -nostdin -v error -xerror -err_detect explode
       -threads 1 -filter_threads 1 -i VIDEO
       -map 0:STREAM_INDEX -an -sn -dn -threads 1
       -fps_mode passthrough -progress pipe:1 -stats_period 5
       -nostats -f null -
```

Job **36271** (wn01.e4.cluster, December 20) used eight CPUs, eight workers, 8 GB requested memory, no GPU and an eight-hour time limit. It completed in 1,277 seconds (21 minutes 17 seconds), with all videos meeting the script's strict success conditions.

| Original split | Successful full decodes | Decoded frames |
| --- | ---: | ---: |
| train | 3,656 | 23,523,366 |
| only_gradual | 1,760 | 5,907,246 |
| test | 500 | 3,241,806 |
| **Total** | **5,916** | **32,672,418** |

No video-level decoding anomaly was reported, including no strict decode failure, timeout, empty decode or unexpected output-frame duplication/drop. All 500 test videos passed this complete reference decoding check.

The aggregate decoded frame totals match the annotation-declared totals previously reported in Phase 00 for all three splits. This is encouraging but does not prove that the declared frame counts match individual videos, that timestamps/indexing are correct, or that transition annotations are complete. The unavailable video's annotation record remains preserved. Per-video annotation/frame consistency is a Phase 04 requirement.

The decoding job generated an incremental JSONL progress record and a deterministic final record, `audit/video_decode_36271.jsonl`, with SHA-256:

`7fc1373b8ae3fbde9a60e0c7d0e261922e7d3563e4994d08558045f6bfe96de3`

The progress file preserves partial campaign evidence if interrupted; this version of the decoder does not implement automatic resume from that file. No interruption was observed in the completed run.

## 8. Consolidated dataset manifest (03.10)

The consolidation script, `scripts/dataset/build_clipshots_manifest.py`, is explicitly pinned to the acquired local snapshot through its input manifest paths and SHA-256 values.

The script verified:

- Original mapping checksum and 5,917 distinct intended video paths.
- Exact equality of the 5,916 eligible mapping paths, extracted receipt paths, metadata paths and full decoding result paths.
- Original annotation digests and complete annotation key coverage by split.
- Correspondence of each available video identity (split, filename, size) and SHA-256 across the extraction receipt, metadata and decoding record.
- Positive decoded frame counts and the required `METADATA_OK` and `DECODE_OK` states for available videos.
- The one excluded zero-byte source member, preserved in the resulting dataset manifest.

### 8.1 Canonical output schema

The resulting release has one consolidated JSONL record per original annotation entry and a separate JSON provenance record. The manifest is external to Git alongside the dataset.

| Field | Meaning |
| --- | --- |
| schema_version | Manifest schema version (1) |
| split | Original ClipShots split |
| filename | Original video basename |
| archive_path | Recorded path in the source tar archive |
| relative_path | Intended video path relative to the dataset root |
| size_bytes | Source member payload size |
| annotation_available | Original annotation entry exists |
| available | Physical extraction, metadata and full decode were verified |
| status | Explicit availability state |
| sha256 | Extracted video SHA-256, or null if unavailable |
| decoded_frames | Positive validated FFmpeg frame count, or null if unavailable |
| metadata | Selected stream/format fields, or null if unavailable |

The metadata object summarizes the stream index, codec, width, height, pixel format, average and nominal frame-rate strings, time base, declared stream frame count and stream/container durations. Original FFprobe data remain in the detailed metadata manifest. A declared frame count or duration may be absent from a container and is not substituted with a fabricated value.

Status distribution:

| Status | Records | Interpretation |
| --- | ---: | --- |
| DECODE_VERIFIED | 5,916 | Physical file and complete strict decode verified |
| UNAVAILABLE_ZERO_BYTE | 1 | Original archive member has no payload; not extracted |
| **Total** | **5,917** | Original annotation inventory preserved |

Downstream code must check `available` and the status, not merely construct a path or assume that every manifest row is a usable example. `DECODE_VERIFIED` concerns physical and multimedia validity; it does not authorize use of a record as a training example until annotation semantics and split policies have been established.

### 8.2 Final manifest integrity

| Output path (relative to dataset root) | Contents | SHA-256 |
| --- | --- | --- |
| manifests/dataset_manifest.jsonl | 5,917 consolidated records | `f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00` |
| manifests/dataset_manifest_provenance.json | Input checksums, original annotation checksums and split/status/frame counts | `2408323202bcdcc6a3624ba9d2796bba539952f2e989891c5a924f3ea3c8ea38` |

The consolidated manifest was generated and its 5,917-line count and matching SHA-256 were verified on the cluster. The final observed frame and split counts are those in Section 7.2.

## 9. Execution and reproducibility evidence

### 9.1 Slurm campaign

| Job ID | Activity | Requested CPUs | Requested RAM | Elapsed (s) | Outcome |
| --- | --- | ---: | --- | ---: | --- |
| 36087 | Combined gzip integrity | 1 | 2 GB | 318 | PASS |
| 36088 | Complete archive inventory | 1 | 2 GB | 347 | PASS |
| 36094 | Selective full extraction | 2 | 2 GB | 516 | PASS |
| 36095 | Independent physical hash verification | 1 | 2 GB | 233 | PASS |
| 36265 | Metadata verification | 4 | 4 GB | 107 | PASS |
| 36271 | Full strict decoding | 8 | 8 GB | 1,277 | PASS |

All listed jobs requested no GPUs. The combined reported job execution durations total 2,798 seconds (46 minutes 38 seconds); this is the sum of elapsed job times, not total CPU time, cluster allocation usage, wall-clock project duration or a benchmark of any SBD detector. The node wn01.e4.cluster is explicitly recorded in the supplied integrity, inventory, physical-validation, metadata and decoding logs. The supplied extraction log excerpt records the job ID and successful completion but does not include its node header.

The cluster's Slurm accounting storage was disabled in Phase 00. Independently retained scheduler output, job IDs, command parameters and manifest checksums provide reproducible acquisition evidence. The absolute data root can be configured at invocation; the local acquisition snapshot's manifest filenames and digests are intentionally pinned for reproducible consolidation.

### 9.2 Audit and provenance registry

The following evidence is retained under `$HOME/datasets/clipshots/`, separate from Git:

| Evidence path | SHA-256 |
| --- | --- |
| audit/archive_inventory_36088.jsonl | `54b4eb198e218d791abe395dc83b71f90d392f2183a142e195111016bedc2de5` |
| audit/annotation_archive_mapping_36088.jsonl | `6c89ffd500b6fe2d7ded523f20b59c98e4e1c5a1d0d424c84f78847a6ed415b0` |
| audit/annotation_sources_36088.json | `e0fdbb09d33c4d6808f17c846278b2dc565817028e66b447608e68d5f1ffe6e7` |
| audit/archive_anomalies_36088.jsonl | `46fb84e88b4d9d686bc7e7df688ebaebd6d80c2f115589017ca3f808fd423bca` |
| manifests/extracted_videos.jsonl | `7a8e6fe1e4e20f93b5ab7cf72c5fc45b737da320031cd121ad7745a9838acfe8` |
| audit/video_metadata_36265.jsonl | `27b2c61cfa7711318b273c2ee12db988a4a95c54bb74172bf9f7f56f509653a6` |
| audit/video_decode_36271.jsonl | `7fc1373b8ae3fbde9a60e0c7d0e261922e7d3563e4994d08558045f6bfe96de3` |
| manifests/dataset_manifest.jsonl | `f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00` |
| manifests/dataset_manifest_provenance.json | `2408323202bcdcc6a3624ba9d2796bba539952f2e989891c5a924f3ea3c8ea38` |

Additional retained evidence includes the extraction provenance JSON, the independent physical-validation log, the extraction software checksum list, the decoding progress JSONL and all six Slurm job logs. Separate SHA-256 values for these additional evidence files were not included in the supplied outputs. The registry records actual reported digests, not independently re-created hashes of inaccessible remote files.

The acquisition and validation scripts are intended for the new repository. The video payloads, original annotation source copies and large audit files remain outside Git; they are not redistributed. The gzip integrity, inventory, physical validation, metadata and decoding scheduler jobs were submitted using inline batch scripts; only the extraction scheduler wrapper is a standalone repository file at this point. Their command procedures and evidence are summarized here.

### 9.3 Example reproducible commands

The verified dataset can be identified without scanning video payloads:

```bash
DATASET_ROOT="$HOME/datasets/clipshots"
wc -l "$DATASET_ROOT/manifests/dataset_manifest.jsonl"
sha256sum "$DATASET_ROOT/manifests/dataset_manifest.jsonl" \
          "$DATASET_ROOT/manifests/dataset_manifest_provenance.json"
```

The verified extraction test suite can be run with temporary files on the dataset audit filesystem:

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HOME/datasets/clipshots/audit" \
python3 -m unittest discover -s tests/unit -p 'test_extract_clipshots.py' -v
```

The manifest can be re-generated from the identical pinned evidence without overwriting a differing existing result:

```bash
python3 scripts/dataset/build_clipshots_manifest.py \
    --dataset-root "$HOME/datasets/clipshots"
```

The extractor's `--execute` flag is deliberately omitted from a routine plan verification, and the large campaigns should not be re-run without a documented reason.

## 10. Decision and limitation updates

The following updates should be reconciled with the current project register when the phase is closed. Existing decisions about external data storage, archive reuse, original annotation preservation, no video redistribution and development-only validation already cover much of this phase; they should not be duplicated.

| Topic | Recorded outcome |
| --- | --- |
| Instructor-approval gate (D044) | The author explicitly authorized Phase 03 dataset preparation while the approval remains pending. Record a scoped exception, rather than mark the instructor approval as received. |
| External data storage | Implemented using `$HOME/datasets/clipshots`. |
| Existing archive reuse | Implemented without a second download or concatenated intermediate. |
| Original annotations | Three unchanged JSON files preserved and hash-verified. |
| Canonical dataset inventory | Use the pinned consolidated manifest with 5,917 original identities and explicit physical availability. |
| Source-file anomaly | Preserve the zero-byte video in the inventory as unavailable; no silent substitution or fabricated label. |
| Physical and multimedia validity | Keep these distinct from annotation validity, training eligibility, and model evaluation. |

The archive-integrity and physical-dataset-coverage limitations from Phase 00 are resolved for the audited snapshot **with a documented zero-byte source exception**. The personal storage allowance and instructor approval remain unverified. Successful extraction of 49.24 GB does not establish a quota policy for larger preprocessed caches. The following items remain open:

1. Annotation indexing convention, interval validity, possible out-of-bounds intervals, and per-video declared versus decoded frame counts.
2. Interpretation and completeness of the supplemental `only_gradual` supervision, including unknown negative labels.
3. Content-level duplicates across splits and the deterministic development-only train/validation split.
4. Discrepancy between the local annotation release and the original ClipShots publication, retained as a version-specific limitation.
5. Resource-aware preprocessing and aspect-ratio policy; no large frame cache has been generated.
6. Final Python/PyTorch training environment, neural GPU compatibility and baseline environment verification.
7. No independent official per-part archive SHA-256 provenance, license/redistribution review, or attempted recovery of the unavailable source video.
8. Further dedicated tests for metadata, decode and consolidation scripts; no automatic decode-campaign resume in the current version.

## 11. Completion criteria and next phase

| Phase 03 deliverable / criterion | Status |
| --- | --- |
| Existing archive identification and size verification | Completed |
| Combined gzip integrity verification | Completed |
| Complete archive inventory and exact annotation filename coverage | Completed |
| Safe selective extraction implementation and 21 synthetic tests | Completed |
| Extraction of all nonempty annotated source members | Completed (5,916/5,917 source entries) |
| Independent physical verification of all extracted videos | Completed (5,916/5,916) |
| All test videos physically available and strictly decodable | Completed (500/500) |
| Full metadata and strict decoding verification | Completed (5,916/5,916) |
| Original annotation preservation and consolidated manifest | Completed |
| Zero-byte source anomaly explicitly documented | Completed |
| Phase 03 report placement and checksum verification | Pending |
| Project documentation and decision register reconciliation | Pending |
| Git staging, closure commit and previous repository preservation recheck | Pending |

The objective and substantive completion criteria of Phase 03 are satisfied with the documented source-data reservation. At the final observed pre-closure repository status, six new code/test/Slurm files were untracked and no Phase 03 commit had been made. The final closure must stage the intended files and report only, preserve earlier report bytes, verify the previous repository's branch/checkpoint and working tree, and record the Phase 03 closure in the coordination documentation. Historical ignored-file integrity is still outside that Git-only preservation check.

The next planned phase is **Phase 04 — Dataset Analysis**. It will analyze the acquired snapshot using its canonical manifest and original JSON annotation files, verify per-video frame counts and coordinate conventions, quantify annotation anomalies and transition distributions, investigate supplemental supervision and plan development-only validation splitting. The test inventory must remain held out from model/threshold selection, and technical availability must not be confused with approval of the eventual training labels.

---

**Evidence basis:** Phase 00 and Phase 02 project reports, user-supplied cluster terminal outputs from December 19–20, 2026, the six recorded Slurm jobs, the extractor test results and external dataset manifest receipts. No new SBD performance results, model training, public dataset redistribution or instructor approval are asserted by this report.
