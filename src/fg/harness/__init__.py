"""Evaluation harness: imports recorded episodes, injects labelled faults into them,
runs campaigns against the server and scores the results. Never part of a deployment:
nothing in ``fg.server`` or ``fg.orchestrator`` imports it."""
