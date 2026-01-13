"""
Pytest Configuration

Configure pytest with markers and fixtures.
"""

import pytest


def pytest_configure(config):
    """Configure custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU"
    )


@pytest.fixture(scope="session")
def device():
    """Provide device fixture."""
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.fixture
def sample_embedding():
    """Provide sample embeddings for testing."""
    import torch
    return torch.randn(100, 64)


@pytest.fixture
def sample_edge_index():
    """Provide sample edge index for testing."""
    import torch
    return torch.randint(0, 100, (2, 500))
