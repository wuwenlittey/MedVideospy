"""Group adjacent retrieval hits while preserving each clip's score."""


def group_search_results(clips, max_regions=4):
    groups = []
    for clip in sorted(clips, key=lambda row: (row["start_time"], row["end_time"])):
        if groups and clip["start_time"] <= groups[-1]["end_time"]:
            group = groups[-1]
            group["end_time"] = max(group["end_time"], clip["end_time"])
            group["clips"].append(clip)
        else:
            groups.append({"start_time": clip["start_time"], "end_time": clip["end_time"],
                           "clips": [clip]})
    for group in groups:
        group["similarity"] = max(clip["similarity"] for clip in group["clips"])
    groups.sort(key=lambda group: (-group["similarity"], group["start_time"]))
    results = groups[:max_regions]
    for group in results:
        subtitles = []
        for clip in group["clips"]:
            for subtitle in clip.get("subtitles", []):
                if subtitle not in subtitles:
                    subtitles.append(subtitle)
        if subtitles:
            group["subtitles"] = sorted(subtitles, key=lambda item: (item["start_time"], item["end_time"]))
    return results
