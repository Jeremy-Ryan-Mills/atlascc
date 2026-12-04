"""Test settings for the RTL sources platform facts are read from.

The repository holds no RTL: `atlascc perf` reads it from checkouts, the cache `platforms --fetch` fills ($ATLASCC_CACHE)
or the build archive ($ATLASCC_RTL_ARCHIVE). Tests that do not test loading itself may use recorded values for facts
whose source is not available (ATLASCC_USE_RECORDED=1, set here unless the environment says otherwise). A test that
needs a source with no recorded stand-in (the PMU event list) fails with SourceUnavailable when the source is
missing; such a failure is reported as a skip with the reason. With the cache or the archive present, every test runs.
"""
import os

import pytest

os.environ.setdefault('ATLASCC_USE_RECORDED', '1')

from atlascc.perf import platform as plat  # noqa: E402

MISSING = [entry['id'] for entry in plat.sources_manifest()['files'] if plat.resolve(entry)['text'] is None]
REASON = (f'needs RTL sources not available here ({", ".join(MISSING[:2])}{", ..." if len(MISSING) > 2 else ""}): '
          'set ATLASCC_RTL_ARCHIVE to the build archive or run atlascc perf platforms --fetch')
_start = {}


def _unavailable(excinfo):
    error = excinfo.value if excinfo else None
    while error is not None:
        if isinstance(error, plat.SourceUnavailable):
            return True
        error = error.__cause__ or error.__context__
    return False


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _start[item.nodeid] = plat.SourceUnavailable.raised


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A failure caused by a missing source (raised now, or a class setup's cached error) becomes a skip."""
    report = (yield).get_result()
    raised = plat.SourceUnavailable.raised > _start.get(item.nodeid, plat.SourceUnavailable.raised)
    if MISSING and report.failed and (raised or _unavailable(call.excinfo)):
        report.outcome = 'skipped'
        report.longrepr = (str(item.path), item.location[1] or 0, f'Skipped: {REASON}')
