from .regions import group_search_results
from videospy.utils import calendar_time_summary


semantic_search_tool = {
    "type": "function",
    "function": {
        "name": "semantic_search",
        "description": (
            "Locate candidate video clips for a text query when the location is unknown. "
            "Inspect explicit question timestamps directly. Retrieves up to {top_k} clips "
            "and optionally groups adjacent hits, ranking regions by their highest clip similarity. "
            "Returns region boundaries, individual clip similarities and available subtitles "
            "in plain text. Results require visual verification and cannot establish total "
            "counts or event order. Out-of-bounds times are clamped; empty or reversed "
            "ranges return no candidates."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The event or content to locate."},
                "start_time": {
                    "type": ["number", "string", "null"],
                    "description": "Search start as seconds, MM:SS or HH:MM:SS (24:04 = 1444 seconds), or null for the video start.",
                },
                "end_time": {
                    "type": ["number", "string", "null"],
                    "description": "Search end as seconds, MM:SS or HH:MM:SS (24:04 = 1444 seconds), or null for the video end.",
                },
            },
            "required": ["query", "start_time", "end_time"],
            "additionalProperties": False,
        },
    },
}


def execute_semantic_search(config: dict, parameters: dict) -> str:
    from .store import normalize_search_range

    max_regions = config.get("max_regions", 4)
    group_results = config.get("group_results", True)
    if group_results and (isinstance(max_regions, bool) or not isinstance(max_regions, int) or max_regions <= 0):
        raise ValueError("max_regions must be a positive integer.")
    index = parameters["video_index"]
    reader = parameters.get("vr")
    search_range = normalize_search_range(parameters["start_time"], parameters["end_time"], index.duration)
    results = index.search(parameters["query"], search_range["start_time"], search_range["end_time"])
    if group_results:
        results = group_search_results(results, max_regions)
    lines = [
        f"Search range: {search_range['start_time']:.1f} to {search_range['end_time']:.1f} seconds. "
        "All times are measured from video start."
    ]
    if search_range["clamped"]:
        lines.append("The requested range was clamped to video boundaries.")
    if search_range["end_time"] <= search_range["start_time"]:
        lines.append("No search was performed: the adjusted range is empty or reversed.")
    elif not results:
        lines.append("No candidates were returned. This does not prove that the event is absent.")
    else:
        ranking = "highest clip similarity" if group_results else "similarity"
        lines.append(
            f"Returned candidates: {len(results)}, ranked by {ranking}. "
            "These are unverified retrieval matches and may not cover all relevant events. "
            "Similarity is not confidence."
        )
    for position, result in enumerate(results, 1):
        if group_results:
            lines.append(
                f"\nCandidate {position}: region {result['start_time']:.1f} to {result['end_time']:.1f} seconds."
            )
            for clip in result["clips"]:
                lines.append(
                    f"  - {clip['start_time']:.1f} to {clip['end_time']:.1f} seconds. "
                    f"Cosine similarity: {clip['similarity']:.3f}."
                )
        else:
            lines.append(
                f"\nCandidate {position}: {result['start_time']:.1f} to {result['end_time']:.1f} seconds. "
                f"Cosine similarity: {result['similarity']:.3f}."
            )
        calendar = calendar_time_summary(reader, [(result['start_time'], result['end_time'])] + [
            (subtitle['start_time'], subtitle['end_time']) for subtitle in result.get('subtitles', [])
        ])
        if calendar:
            lines.append(calendar)
        if result.get("subtitles"):
            lines.append("Indexed subtitles (verbatim):")
            for subtitle in result["subtitles"]:
                lines.append(
                    f"[{subtitle['start_time']:.1f} to {subtitle['end_time']:.1f} seconds]"
                    f" {subtitle['subtitle']}"
                )
    return "\n".join(lines)
