"""Verify frozen priors and manifests without model calls or external packages."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indices(path):
    value = read(path)
    if isinstance(value, dict):
        value = value.get("sample_indices", value.get("sample_ids", value.get("indices")))
    require(isinstance(value, list), f"Invalid manifest: {path}")
    require(len(value) == len(set(value)), f"Duplicate indices: {path}")
    return set(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medvidbench-metadata", type=Path)
    args = parser.parse_args()
    hashes = read("docs/priors/assets.sha256.json")
    for name, expected in hashes.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
                f"Asset changed: {name}")
    print(f"SHA-256: {len(hashes)} frozen assets/manifests verified")
    mh = Path("experiments/test/medhorizon")
    heldout = indices(mh / "full_fixed20_heldout.json")
    shards = [indices(mh / f"full_fixed20_heldout_gpu{i}.json") for i in range(2)]
    require(len(heldout) == 947 and not shards[0] & shards[1]
            and set.union(*shards) == heldout, "MH held-out shard mismatch")
    require(len(set(read("benchmark/medhorizon/assets/time_prior_fixed20_seed42.json")
                    ["source_video_ids"])) == 68, "Expected 68 MH source videos")
    for prefix in ["time_prior_fixed20_pr", "time_prior_fixed20_sd", "ir_fixed20"]:
        train, test = [indices(mh / f"{prefix}_{part}.json") for part in ["train", "test"]]
        require(not train & test and not train & heldout and test <= heldout,
                f"MH source/test mismatch: {prefix}")
    print("MedHorizon: 947 held-out questions; source/test question sets disjoint")
    mv = Path("experiments/data_splits/main/medvidbench")
    prior = read("benchmark/medvidbench/assets/final_routed_prior_seed42.json")
    all_test, all_source_videos, all_test_videos = set(), set(), set()
    metadata = json.loads(args.medvidbench_metadata.read_text()) if args.medvidbench_metadata else None

    def videos(ids):
        result = set()
        for index in ids:
            sample = metadata[index]
            source = sample.get("data_source", sample.get("dataset_name", ""))
            video = (sample.get("metadata") or {}).get("video_id")
            require(bool(source) and video is not None, f"Missing video identity: {index}")
            result.add(f"{source}::{video}")
        return result

    for name, protocol in prior["protocol"]["components"].items():
        train, test = indices(protocol["source_manifest"]), indices(protocol["test_manifest"])
        require(not train & test, f"Source/test question overlap: {name}")
        require(not all_test & test, f"Duplicate task test questions: {name}")
        require(len(test) == protocol["test_questions"], f"Test count mismatch: {name}")
        all_test.update(test)
        if metadata is not None:
            source_videos, test_videos = videos(train), videos(test)
            require(not source_videos & test_videos, f"Task video overlap: {name}")
            all_source_videos.update(source_videos)
            all_test_videos.update(test_videos)
    require(len(all_test) == 3267 and all_test == indices(mv / "current_routes_test_seed42.json"),
            "MV combined manifest mismatch")
    print("MedVidBench: 8 components; 3,267 unique test questions")
    if metadata is not None:
        print(f"Task video disjointness verified; cross-task union source={len(all_source_videos)}, "
              f"test={len(all_test_videos)}, overlap={len(all_source_videos & all_test_videos)}")
        print("Component manifests checked; audit TAL's additional DVC sources separately.")
    else:
        print("Video isolation requires --medvidbench-metadata; question sets alone cannot establish it.")


if __name__ == "__main__":
    main()
