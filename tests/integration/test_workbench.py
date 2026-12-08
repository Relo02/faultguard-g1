from fastapi.testclient import TestClient

from fg.harness.workbench import Workbench, create_workbench_app


def test_operator_sequence_over_http(cfg, trained, held_out):
    with TestClient(create_workbench_app(Workbench(cfg, planner="rule_based"))) as client:
        session = client.get("/api/session").json()
        assert session["workbench"] and session["discriminator"] == "binary_classifier"
        assert client.get("/").status_code == 200 and client.get("/static/app.js").status_code == 200
        listed = client.get("/api/recordings").json()
        assert {r["episode"] for r in listed["recordings"]} >= set(held_out) and listed["tasks"]
        assert any(i["name"] == "encoder_noise" and "joint:left_elbow" in i["targets"]
                   for i in client.get("/api/injectors").json()["injectors"])
        assert client.get("/api/records").status_code == 409          # nothing chosen yet
        assert client.post("/api/analysis", json={"episode": "nope"}).status_code == 404

        # 1 + 2: choose a recording with a hidden fault; the discriminator answers yes or no only
        view = client.post("/api/analysis", json={"episode": held_out[0], "seed": 3, "inject": {
            "mode": "chosen", "type": "oscillation", "target": "joint:left_elbow", "onset": 3}}).json()
        assert view["screening"]["faulty"] and set(view["screening"]) == {"episode", "faulty", "score", "threshold", "windows"}
        # 3: the orchestrator says what and where
        view = client.post("/api/analysis/diagnose", json={}).json()
        block = view["answer"]["report"]["verdict_block"]
        hit = next(v for v in block if v["component"] == "joint:left_elbow")
        assert hit["verdict"] == "CONFIRMED" and hit["fault_type"] == "oscillation"
        # the page's live display and the robot viewer read the same analysis
        activity = client.get("/api/analysis/activity").json()
        assert activity["stage"] == "diagnosed" and activity["trace"][-1]["tool"] == "simulate_correction"
        viewer = client.get("/api/viewer").json()
        assert viewer["frames"] > 100 and "left_elbow_joint" in viewer["corrected"] and viewer["original"] is not None
        assert client.get("/api/viewer/video").status_code == 404 and client.get("/api/viewer/depth").status_code == 404
        # 4: evidence, record, decision
        evidence = client.get(f"/api/findings/{hit['finding_id']}/evidence").json()
        assert evidence["signals"] and len(evidence["finding"]["fused"]) == evidence["finding"]["windows"]
        record = client.get("/api/records").json()["records"][0]
        decided = client.post(f"/api/records/{record['record_id']}/decision", json={"decision": "ACCEPT", "automatic": True})
        assert decided.json()["state"] == "ACKNOWLEDGED" and decided.json()["automatic"] is False
        assert client.post(f"/api/records/{record['record_id']}/decision", json={"decision": "ACCEPT"}).status_code == 409
        # a hidden random case reveals its truth only on request, and a new recording replaces the old
        view = client.post("/api/analysis", json={"episode": held_out[-1], "seed": 1, "inject": {"mode": "random"}}).json()
        assert view["truth"] is None
        assert client.post("/api/analysis/reveal", json={}).json()["truth"] is not None
        form = client.post("/api/form", json={"targets": ["region:legs"], "interval": {"duration_s": 10}}).json()
        assert form["kind"] == "report" and form["report"]["composed_by"] == "structured_form"
