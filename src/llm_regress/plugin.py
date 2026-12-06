"""The pytest plugin: options, fixtures, replay misses as skips, and a cost summary.

Installed through the `pytest11` entry point, so `pip install llm-regress` is all it takes.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from .judge import LLMJudge
from .llm import Cache, LLMClient, ReplayMiss
from .snapshot import SnapshotStore

DEFAULT_MODEL = "gemini/gemma-4-31b-it"
_CLIENT = pytest.StashKey[LLMClient]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llm-regress")
    group.addoption("--llm-model", default=None,
                    help=f"judge model, any LiteLLM name (env LLM_REGRESS_MODEL, default {DEFAULT_MODEL})")
    group.addoption("--llm-mode", choices=("live", "replay"), default=None,
                    help="live: call the model on a cache miss; replay: cache only, a miss skips "
                         "the test (env LLM_REGRESS_MODE, default live)")
    group.addoption("--llm-cache-dir", default=None,
                    help="where recorded answers live (default <rootdir>/.llm_cache)")
    group.addoption("--llm-samples", type=int, default=1,
                    help="judge each output N times and take the majority vote")
    group.addoption("--llm-update-snapshots", action="store_true",
                    help="overwrite snapshots with the current outputs")


def pytest_configure(config: pytest.Config) -> None:
    load_dotenv()
    mode = config.getoption("--llm-mode") or os.getenv("LLM_REGRESS_MODE", "live").strip() or "live"
    if mode not in ("live", "replay"):
        raise pytest.UsageError(f"LLM_REGRESS_MODE must be live or replay, got {mode!r}")
    model = config.getoption("--llm-model") or os.getenv("LLM_REGRESS_MODEL", "").strip() or DEFAULT_MODEL
    cache_dir = config.getoption("--llm-cache-dir") or Path(config.rootpath) / ".llm_cache"
    rpm = float(os.getenv("LLM_REGRESS_RPM", "0").strip() or 0)
    config.stash[_CLIENT] = LLMClient(model=model, cache=Cache(cache_dir), mode=mode, rpm=rpm)


def _skip_replay_misses():
    try:
        return (yield)
    except ReplayMiss as exc:
        pytest.skip(f"replay mode: {exc}")


# A miss can happen in a fixture (setup) or in the test body (call): both become skips.
@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item):
    return (yield from _skip_replay_misses())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    return (yield from _skip_replay_misses())


@pytest.fixture(scope="session")
def llm_client(pytestconfig: pytest.Config) -> LLMClient:
    """The shared client: same cache, mode and cost counter for the app and the judge."""
    return pytestconfig.stash[_CLIENT]


@pytest.fixture(scope="session")
def llm_judge(llm_client: LLMClient, pytestconfig: pytest.Config) -> LLMJudge:
    return LLMJudge(llm_client, samples=pytestconfig.getoption("--llm-samples"))


@pytest.fixture
def llm_snapshot(request: pytest.FixtureRequest, llm_judge: LLMJudge) -> SnapshotStore:
    """Snapshots live next to the test file, in __llm_snapshots__/."""
    directory = Path(request.node.path).parent / "__llm_snapshots__"
    return SnapshotStore(directory, llm_judge, update=request.config.getoption("--llm-update-snapshots"))


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    client = config.stash.get(_CLIENT, None)
    if client is None:
        return
    s = client.stats
    if not (s.live_calls or s.cache_hits or s.replay_misses):
        return
    terminalreporter.write_sep("-", "llm-regress")
    terminalreporter.write_line(
        f"mode {client.mode}, judge {client.model}: {s.live_calls} live calls, "
        f"{s.cache_hits} from cache, {s.replay_misses} replay misses, cost ${s.cost_usd:.4f}"
    )
