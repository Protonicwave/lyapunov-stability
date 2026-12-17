from collections.abc import Iterator

import pytest

from lyapunov.sandbox import DockerSandbox, Limits


@pytest.fixture(scope="session")
def sandbox() -> Iterator[DockerSandbox]:
    """One container for the whole run; needs the image built from sandbox/Dockerfile."""
    box = DockerSandbox(limits=Limits(timeout_seconds=2))
    yield box
    box.close()
