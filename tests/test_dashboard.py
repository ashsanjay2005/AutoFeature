import dash

import visualize


def test_each_session_receives_initial_graph(monkeypatch, graph_with_experiments):
    monkeypatch.setattr(visualize, "DEFAULT_GRAPH_PATH", graph_with_experiments.path)
    args = (0, ["Feature", "Experiment"], "")
    initial, fingerprint = visualize.update_graph_elements(*args, None)
    assert initial
    assert visualize.update_graph_elements(*args, fingerprint)[0] is dash.no_update
    assert visualize.update_graph_elements(*args, None)[0] == initial
