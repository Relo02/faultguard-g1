import json

from fg.cli import main
from fg.harness.campaign import CampaignSpec, CaseSpec, GenerateSpec, run_campaign
from fg.harness.faults import FaultSpec


async def test_campaign_scores_discriminator_stage_and_answers(cfg, trained, held_out, tmp_path):
    spec = CampaignSpec(name="t", planner="rule_based", generate=GenerateSpec(cases=6, healthy_share=0.34, seed=1,
                        kinds=["encoder_noise", "stream_gap", "frozen_encoder", "tactile_dropout"]),
                        cases=[CaseSpec(case="named", episode=held_out[0], decisions="accept_all",
                                        faults=[FaultSpec(type="oscillation", target="joint:left_knee", onset=2.0)])])
    report = await run_campaign(cfg, spec, tmp_path / "out")
    m = report["metrics"]
    assert m["cases"] == 7 and m["discriminator"]["fp"] == 0 and m["discriminator"]["recall"] == 1.0
    assert m["stage"]["detection_rate"] == 1.0 and m["stage"]["false_confirmations"] == 0
    assert m["pipeline"]["accuracy"] == 1.0
    named = next(c for c in report["cases"] if c["case"] == "named")
    assert named["records"][0]["state"] == "ACKNOWLEDGED"
    healthy = [c for c in report["cases"] if not c["has_fault"]]
    assert healthy and all(not c["diagnosed"] for c in healthy)     # the orchestrator only sees what was flagged
    for name in ("report.json", "metrics.csv", "summary.html", "campaign.yaml"):
        assert (tmp_path / "out" / name).stat().st_size > 0
    assert json.loads((tmp_path / "out" / "report.json").read_text())["metrics"] == m


def test_command_line(cfg, trained, held_out, data_dir, monkeypatch, capsys):
    monkeypatch.setenv("FG_DATA_DIR", str(data_dir))
    assert main(["checks", "list"]) == 0 and "encoder_noise" in capsys.readouterr().out
    assert main(["tools", "list"]) == 0 and "run_diagnosis" in capsys.readouterr().out
    assert main(["plugins", "list"]) == 0 and "binary_classifier" in capsys.readouterr().out
    assert main(["episodes", "list"]) == 0 and held_out[0] in capsys.readouterr().out
    assert main(["episodes", "screen", held_out[0]]) == 0 and "healthy" in capsys.readouterr().out
    assert main(["analyze", held_out[0], "--inject", "encoder_noise@joint:left_elbow", "--planner", "rule_based",
                 "--no-save"]) == 0
    out = capsys.readouterr().out
    assert "FAULTY" in out and "[CONFIRMED] Encoder noise - left elbow joint" in out
    assert main(["analyze", "no/such/recording", "--no-save"]) == 1
