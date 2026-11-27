import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def bound_cpu_threads():
    """Keep CPU tests small and consistent on shared CI runners."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
