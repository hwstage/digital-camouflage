"""Allow tests to run directly in a freshly extracted, cache-free release."""


def pytest_configure(config):
    (config.rootpath / ".cache").mkdir(exist_ok=True)
