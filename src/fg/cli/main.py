from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from fg.core.config import AppConfig, load_config, load_topology
from fg.core.platform import current_platform


def _config(args, **overrides) -> AppConfig:
    if getattr(args, "images", False):  # camera pictures may leave the server, to the language model
        overrides.setdefault("tools", {})["allow_images"] = True
    return load_config(getattr(args, "config", None), overrides or None)


def _print(data) -> None:
    print(json.dumps(data, indent=2, default=str))


def _run_uvicorn(app, cfg: AppConfig, port: int | None) -> None:
    import uvicorn

    platform = current_platform()
    platform.configure_event_loop()
    uvicorn.run(app, host=cfg.server.host, port=port or cfg.server.port, log_level="warning")


# ---- server and orchestrator ---------------------------------------------------------------
def cmd_serve(args) -> int:
    from fg.server.app import ServerApp
    from fg.server.gateway.http import create_app

    overrides: dict = {}
    if args.source:
        overrides["source"] = {"kind": args.source, "params": {}}
    if args.episode:
        overrides["source"] = {"kind": "replay", "params": {"episode": args.episode, "speed": args.speed}}
    if args.port:
        overrides["server"] = {"port": args.port}  # also what the Orchestrator reads to find us
    cfg = _config(args, **overrides)
    server = ServerApp.build(cfg)
    info = server.write_runtime_info()
    port = cfg.server.port
    print(f"FaultGuard-G1 server on http://{cfg.server.host}:{port}  (source: {cfg.source.kind}; "
          f"session: {server.session_dir}; link tokens: {info})", flush=True)
    child = None
    if args.with_orchestrator:
        argv = [current_platform().python_executable(), "-m", "fg.cli", "orchestrator", "--exit-with-server"]
        if args.config:
            argv[3:3] = ["--config", str(args.config)]
        if args.planner:
            argv += ["--planner", args.planner]
        child = current_platform().spawn(argv)
    try:
        _run_uvicorn(create_app(server), cfg, args.port)
    finally:
        if child is not None:
            current_platform().terminate(child)
    return 0


def cmd_orchestrator(args) -> int:
    from fg.orchestrator.app import OrchestratorApp, mcp_client, serve
    from fg.server.app import read_runtime_info

    overrides = {"orchestrator": {"llm": {"model": args.model}}} if args.model else {}
    cfg = _config(args, **overrides)
    info = read_runtime_info()
    url = args.server or (info or {}).get("url") or f"http://{cfg.server.host}:{cfg.server.port}"
    token = (info or {}).get("tokens", {}).get("orchestrator", "")

    async def run() -> None:
        client = mcp_client(url, token)
        app = OrchestratorApp.build(cfg, client, planner=args.planner)
        note = f" (language model unavailable: {app.llm_error})" if app.llm_error else ""
        print(f"Orchestrator for {url}; planner: {app.planner_name}{note}", flush=True)
        stop = asyncio.Event()
        current_platform().install_shutdown_handlers(asyncio.get_running_loop(), stop.set)
        try:
            await serve(app, url, token, stop=stop, reconnect=not args.exit_with_server)
        finally:
            await client.close()

    current_platform().configure_event_loop()
    asyncio.run(run())
    return 0


def cmd_workbench(args) -> int:
    from fg.harness.workbench import Workbench, create_workbench_app

    cfg = _config(args)
    workbench = Workbench(cfg, planner=args.planner)
    port = args.port or cfg.server.port
    paths = cfg.paths.resolved()
    print(f"FaultGuard-G1 workbench on http://{cfg.server.host}:{port}  (recordings: {paths.episodes_dir}; "
          f"discriminator: {getattr(workbench.pipeline.discriminator, 'kind', 'not trained - run fg train')})")
    _run_uvicorn(create_workbench_app(workbench), cfg, args.port)
    return 0


def _post(url: str, payload: dict, timeout: float = 300.0) -> dict:
    import urllib.request

    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost API
        return json.loads(response.read().decode())


def _server_url(args) -> str:
    from fg.server.app import read_runtime_info

    cfg = _config(args)
    return args.server or (read_runtime_info() or {}).get("url") or f"http://{cfg.server.host}:{cfg.server.port}"


def cmd_ask(args) -> int:
    answer = _post(_server_url(args) + "/api/prompts", {"text": " ".join(args.text)})
    _print(answer) if args.json else print(answer["text"])
    return 0


def cmd_request(args) -> int:
    answer = _post(_server_url(args) + "/api/form", json.loads(Path(args.file).read_text(encoding="utf-8")))
    _print(answer) if args.json else print(answer["text"])
    return 0


def cmd_assets_fetch(args) -> int:
    from fg.harness.assets import fetch_assets

    target = _config(args).paths.resolved().data_dir / "assets"
    state = fetch_assets(target, progress=lambda m: print(m, flush=True))
    print(f"viewer assets in {target}: {'ready' if state['ready'] else 'incomplete'}")
    return 0 if state["ready"] else 1


# ---- recordings ------------------------------------------------------------------------------
def cmd_episodes_fetch(args) -> int:
    from fg.harness.datasets import fetch

    cfg = _config(args)
    done = fetch(cfg.paths.resolved().episodes_dir, args.dataset, layout=args.layout, root=args.root,
                 indices=args.index or None, limit=args.limit, min_s=args.min_s, max_s=args.max_s, task=args.task,
                 frames=args.frames, depth=args.depth, existing=args.existing,
                 progress=lambda e: print(f"{e['episode']}  {e['duration_s']} s  {e['task']}", flush=True))
    print(f"{len(done)} episodes in {cfg.paths.resolved().episodes_dir}")
    return 0


def cmd_episodes_list(args) -> int:
    from fg.harness.episodes import list_episodes, open_named
    from fg.harness.training import held_out_episodes

    cfg = _config(args)
    root = cfg.paths.resolved().episodes_dir
    held_out = set(held_out_episodes(cfg) or [])
    for name in list_episodes(root, args.pattern):
        meta = open_named(root, name).meta
        if args.task and args.task.lower() not in str(meta.get("task", "")).lower():
            continue
        split = "eval " if name in held_out else "train"
        print(f"{name}  {split}  {float(meta.get('duration', 0)):6.1f} s  {meta.get('task', '')}")
    return 0


def cmd_episodes_synth(args) -> int:
    from fg.harness.synth import write_synthetic

    cfg = _config(args)
    path = write_synthetic(cfg, args.name, args.duration, args.seed)
    print(path)
    return 0


def cmd_episodes_screen(args) -> int:
    """The discriminator alone: which of these recordings look faulty."""
    from fg.harness.discriminator import load_discriminator
    from fg.harness.episodes import list_episodes, open_named, replay_windows

    cfg = _config(args, lockstep=True)
    topology = load_topology(cfg.topology)
    discriminator = load_discriminator(cfg, topology)
    if discriminator is None:
        print("no discriminator model: run 'fg train' first", file=sys.stderr)
        return 2
    root = cfg.paths.resolved().episodes_dir
    names = [n for pattern in args.episodes for n in list_episodes(root, pattern)] if args.episodes else list_episodes(root)
    rows = [discriminator.screen(n, replay_windows(cfg, topology, open_named(root, n))).as_dict() for n in names]
    if args.json:
        _print(rows)
    else:
        for r in rows:
            print(f"{'FAULTY ' if r['faulty'] else 'healthy'}  score {r['score']:.3f} (threshold {r['threshold']:.3f})  {r['episode']}")
    return 0


def cmd_analyze(args) -> int:
    """One recording through the whole pipeline, in the terminal."""
    from fg.harness.faults import FaultSpec
    from fg.harness.pipeline import Pipeline

    cfg = _config(args)
    faults = []
    for item in args.inject or []:
        kind, _, target = item.partition("@")
        faults.append(FaultSpec(type=kind, target=target, onset=args.onset))

    async def run() -> int:
        pipeline = Pipeline(cfg, planner=args.planner, persist=not args.no_save)
        analysis = await pipeline.open(args.episode, faults, args.seed)
        try:
            print(f"Recording  {analysis.episode}  ({analysis.meta.get('task', '')}, {analysis.duration:.1f} s)")
            s = analysis.screening
            if s is None:
                print("Discriminator  not trained (run 'fg train'); asking the orchestrator anyway")
            else:
                print(f"Discriminator  {'FAULTY' if s.faulty else 'healthy'}  (score {s.score:.3f}, threshold {s.threshold:.3f})")
            if s is None or s.faulty or args.always:
                answer = await pipeline.diagnose(analysis, args.prompt)
                print(f"\nOrchestrator ({analysis.planner})\n{answer.text}")
            else:
                print("Nothing to diagnose: the recording looks healthy (use --always to ask anyway).")
            if faults:
                print("\nInjected: " + ", ".join(f"{t.injector} on {t.component} from {t.t0:.1f} s" for t in analysis.truth))
        finally:
            await pipeline.close(analysis)
        return 0

    return asyncio.run(run())


# ---- training and campaigns ----------------------------------------------------------------
def cmd_train(args) -> int:
    from fg.core.config import load_yaml
    from fg.harness.training import KINDS, train

    spec = load_yaml(args.model) if args.model else {}
    kinds = spec.get("kinds") or ([spec["kind"]] if spec.get("kind") else None) or args.kinds or list(KINDS)
    if kinds == ["all"]:
        kinds = list(KINDS)
    cfg = _config(args, lockstep=True)
    summary = train(cfg, load_topology(cfg.topology), kinds=kinds, pattern=spec.get("episodes"),
                    eval_share=float(spec.get("eval_share", args.eval_share)), seed=int(spec.get("seed", args.seed)),
                    discriminator_kind=spec.get("discriminator", args.discriminator),
                    progress=lambda m: print(m, flush=True))
    _print(summary)
    return 0


def cmd_campaign_run(args) -> int:
    from datetime import datetime

    from fg.harness.campaign import load_campaign, run_campaign

    cfg = _config(args)
    spec = load_campaign(args.file)
    if args.planner:
        spec = spec.model_copy(update={"planner": args.planner})
    out = Path(args.out) if args.out else cfg.paths.resolved().campaigns_dir / f"{spec.name}-{datetime.now():%Y%m%d-%H%M%S}"

    def progress(r: dict) -> None:
        flag = {None: "-", True: "flagged", False: "passed"}[r["flagged"]]
        print(f"{'ok  ' if r['pipeline_correct'] else 'MISS'}  {r['case']:<34} {flag:<8} {r['wall_s']:.1f} s", flush=True)

    report = asyncio.run(run_campaign(cfg, spec, out, progress=progress))
    _summary(report)
    print(f"\n{out}")
    return 0


def _summary(report: dict) -> None:
    from fg.harness.export import flatten

    for name, value in flatten(report["metrics"]):
        if not name.startswith("stage.per_fault"):
            print(f"{name:<44} {value}")
    print("stage, per injected fault (injected / detected / type right):")
    for name, row in report["metrics"]["stage"]["per_fault"].items():
        print(f"  {name:<22} {row['n']:>3} / {row['detected']:>3} / {row['classified']:>3}")


def cmd_campaign_report(args) -> int:
    from fg.harness.campaign import read_report

    report = read_report(args.dir)
    _print(report) if args.json else _summary(report)
    return 0


# ---- catalogues ------------------------------------------------------------------------------
def cmd_checks_list(args) -> int:
    from fg.server.stage.factory import build_catalogue

    cfg = _config(args)
    catalogue = build_catalogue(cfg, load_topology(cfg.topology), cfg.paths.resolved().models_dir)
    entries = catalogue.entries()
    if args.json:
        _print(entries)
    else:
        for e in entries:
            print(f"{e['code']:<4} {e['id']:<22} {e['method']:<7} {e['layer']:<14} {e['description']}")
    return 0


def cmd_tools_list(args) -> int:
    from fg.core.plugins import load_modules, registry
    from fg.server.tools.server import BUILTIN  # noqa: F401

    cfg = _config(args)
    load_modules([BUILTIN, *cfg.plugins.modules])
    for name in registry.names("tool"):
        cls = registry.get("tool", name)
        roles = [role for role, allowed in cfg.tools.allow.items() if name in allowed]
        print(f"{name:<22} roles: {', '.join(roles) or 'none':<24} {cls.description}")
    return 0


def cmd_plugins_list(args) -> int:
    from fg.core.plugins import load_modules, registry
    from fg.server.app import load_plugins
    from fg.server.stage.factory import CHECKS_PACKAGE
    from fg.core.plugins import load_package

    cfg = _config(args)
    load_plugins(cfg)
    load_package(CHECKS_PACKAGE)
    load_modules(["fg.server.tools.builtin", "fg.harness.injectors", "fg.harness.datasets", "fg.harness.discriminator",
                  "fg.orchestrator.providers.anthropic", "fg.orchestrator.providers.openai_compatible",
                  "fg.orchestrator.planner", "fg.server.stage.fusion", "fg.server.stage.classify"])
    for kind in ("check", "tool", "source", "injector", "dataset", "discriminator", "planner", "llm_provider",
                 "fusion", "classifier", "episode_reader", "platform"):
        print(f"{kind:<15} {', '.join(registry.names(kind))}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fg", description="FaultGuard-G1: on-demand fault diagnosis for a humanoid robot.")
    parser.add_argument("--config", type=Path, help="YAML file merged over the packaged defaults")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="start the Diagnostic Server on a live source (sim, replay or g1)")
    p.add_argument("--source", help="source plugin: sim, replay, g1")
    p.add_argument("--episode", help="replay this recording as if live")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--port", type=int)
    p.add_argument("--with-orchestrator", action="store_true", help="also start the Orchestrator process")
    p.add_argument("--planner", choices=["llm", "rule_based"])
    p.add_argument("--images", action="store_true", help="let the language model see camera frames (sends pictures to the model provider)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("orchestrator", help="start the Orchestrator and connect it to the server")
    p.add_argument("--model")
    p.add_argument("--planner", choices=["llm", "rule_based"])
    p.add_argument("--server", help="server URL (default: the running server of this user)")
    p.add_argument("--exit-with-server", action="store_true", help="stop when the server goes away instead of reconnecting")
    p.set_defaults(fn=cmd_orchestrator)

    p = sub.add_parser("workbench", help="operator interface for recorded tasks: choose, screen, diagnose")
    p.add_argument("--port", type=int)
    p.add_argument("--planner", choices=["llm", "rule_based"])
    p.add_argument("--images", action="store_true", help="let the language model see camera frames (sends pictures to the model provider)")
    p.set_defaults(fn=cmd_workbench)

    p = sub.add_parser("analyze", help="run one recording through discriminator and orchestrator")
    p.add_argument("episode")
    p.add_argument("--inject", action="append", metavar="TYPE@TARGET", help="e.g. encoder_noise@joint:left_elbow")
    p.add_argument("--onset", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt")
    p.add_argument("--planner", choices=["llm", "rule_based"])
    p.add_argument("--images", action="store_true", help="let the language model see camera frames (sends pictures to the model provider)")
    p.add_argument("--always", action="store_true", help="ask the orchestrator even if the recording looks healthy")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("ask", help="send a prompt to the running server")
    p.add_argument("text", nargs="+")
    p.add_argument("--server")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("request", help="send a structured request (JSON file) to the running server")
    p.add_argument("file")
    p.add_argument("--server")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_request)

    p = sub.add_parser("assets", help="files of the 3D robot viewer")
    a = p.add_subparsers(dest="assets_command", required=True)
    q = a.add_parser("fetch", help="download the G1 robot model (URDF, meshes) and the 3D library into the data directory")
    q.set_defaults(fn=cmd_assets_fetch)

    p = sub.add_parser("episodes", help="recordings: import, list, screen")
    es = p.add_subparsers(dest="episodes_command", required=True)
    q = es.add_parser("fetch", help="import recordings of a dataset (default: Humanoid Everyday, G1)")
    q.add_argument("--dataset", default="humanoid_everyday")
    q.add_argument("--layout", help="layout YAML (default: the packaged one of the dataset)")
    q.add_argument("--root", help="local copy of the dataset (default: read from the Hugging Face Hub)")
    q.add_argument("--index", type=int, action="append", help="episode index (repeatable)")
    q.add_argument("--limit", type=int, default=10)
    q.add_argument("--min-s", type=float, default=20.0)
    q.add_argument("--max-s", type=float)
    q.add_argument("--task", help="only tasks whose name contains this")
    q.add_argument("--frames", action="store_true", help="also import camera images from the episode videos (needs ffmpeg)")
    q.add_argument("--depth", action="store_true", help="also import depth images for the 3D viewer (reads about 190 MB per recording)")
    q.add_argument("--existing", action="store_true", help="the recordings already imported, instead of choosing new ones")
    q.set_defaults(fn=cmd_episodes_fetch)
    q = es.add_parser("list")
    q.add_argument("pattern", nargs="?")
    q.add_argument("--task")
    q.set_defaults(fn=cmd_episodes_list)
    q = es.add_parser("screen", help="run the discriminator on recordings")
    q.add_argument("episodes", nargs="*", help="names or patterns (default: all)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_episodes_screen)
    q = es.add_parser("synth", help="write a synthetic recording (no dataset needed)")
    q.add_argument("name")
    q.add_argument("--duration", type=float, default=60.0)
    q.add_argument("--seed", type=int, default=7)
    q.set_defaults(fn=cmd_episodes_synth)

    p = sub.add_parser("train", help="calibrate the checks and fit the models on training recordings")
    p.add_argument("model", nargs="?", help="model YAML: kinds, episodes, eval_share, seed, discriminator")
    p.add_argument("--kinds", nargs="+", help="calibration anomaly shape classifier discriminator (default: all)")
    p.add_argument("--eval-share", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--discriminator", default="binary_classifier")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("campaign", help="evaluation campaigns")
    cs = p.add_subparsers(dest="campaign_command", required=True)
    q = cs.add_parser("run")
    q.add_argument("file")
    q.add_argument("--out")
    q.add_argument("--planner", choices=["llm", "rule_based"])
    q.add_argument("--images", action="store_true", help="let the language model see camera frames (sends pictures to the model provider)")
    q.set_defaults(fn=cmd_campaign_run)
    q = cs.add_parser("report")
    q.add_argument("dir")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_campaign_report)

    for name, fn in (("checks", cmd_checks_list), ("tools", cmd_tools_list), ("plugins", cmd_plugins_list)):
        p = sub.add_parser(name)
        ls = p.add_subparsers(dest=f"{name}_command", required=True)
        q = ls.add_parser("list")
        q.add_argument("--json", action="store_true")
        q.set_defaults(fn=fn)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"fg: {exc}", file=sys.stderr)
        return 1
