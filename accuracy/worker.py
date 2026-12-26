"""Bind the in-process runner for the diagnostic only."""

runner = None


def bind(worker):
    import worker as state

    state.runner = worker.model_runner
    return type(worker.model_runner).__module__
