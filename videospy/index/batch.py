"""Shared batch execution for benchmark index builders."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import logging
import sys
from threading import Lock
from time import perf_counter

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm


def add_build_arguments(parser):
    parser.add_argument("--sample-manifest", default=None, help="Optional sample manifest; defaults to the entire dataset.")
    parser.add_argument("--mode", choices=("full", "lite", "debug"), default="full")
    parser.add_argument("--config", dest="config_paths", action="append", default=[])
    parser.add_argument("--force", action="store_true", help="Rebuild existing indexes.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent index builds (default: 8).")


@contextmanager
def _index_logging():
    # Successful requests and DB status duplicate the progress/READY output.
    loggers = [logging.getLogger(name) for name in (
        "httpx", "httpcore", "nano-vectordb", "videospy.index.store",
    )]
    previous_levels = [logger.level for logger in loggers]
    try:
        for logger in loggers:
            logger.setLevel(max(logger.getEffectiveLevel(), logging.WARNING))
        with logging_redirect_tqdm():
            yield
    finally:
        for logger, level in zip(loggers, previous_levels):
            logger.setLevel(level)


def build_indexes(items, make_index, index_config, *, workers, force=False, label="Video"):
    """make_index(item, client_factory) returns a VideoIndex, without loading frames."""
    from .client import EmbeddingClient

    shared_client = None
    client_lock = Lock()

    def get_client():
        nonlocal shared_client
        with client_lock:
            if shared_client is None:
                shared_client = EmbeddingClient(
                    index_config.get("model", {}), model_local_path=index_config.get("model_local_path"),
                )
        return shared_client

    def build_one(item):
        started = perf_counter()
        index = make_index(item, get_client)
        database = index.ensure(force=force, progress=True)
        return (f"READY {index.video_id}: clips={len(database)}, "
                f"elapsed={perf_counter() - started:.2f}s, index={index.path.resolve()}")

    started = perf_counter()
    failures = []
    with _index_logging(), tqdm(total=len(items), desc=f"{label} video indexes", position=0,
                                dynamic_ncols=True, mininterval=1) as progress:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(build_one, item): item for item in items}
            for future in as_completed(futures):
                item = futures[future]
                try:
                    tqdm.write(future.result())
                except Exception as error:
                    failures.append(str(item))
                    tqdm.write(f"FAILED {item}: {type(error).__name__}: {error}", file=sys.stderr)
                progress.update(1)
    print(f"Finished: ready={len(items) - len(failures)}, failed={len(failures)}, "
          f"elapsed={perf_counter() - started:.2f}s", flush=True)
    if failures:
        print("Failed video IDs: " + ", ".join(failures), file=sys.stderr)
    return 1 if failures else 0
