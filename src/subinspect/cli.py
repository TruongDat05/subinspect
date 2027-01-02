"""Command line entry point for SubInspect."""

import argparse
import json
from pathlib import Path

import yaml

from .config import SHOTS, read_config
from .data import audit, categories, check_counts, load
from .runner import execute, verify_run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="subinspect", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="check hardware and protocol without downloading weights")
    doctor.add_argument("--config", required=True, type=Path)
    verify = commands.add_parser("verify", help="verify hashes and recompute metrics without DINOv2")
    verify.add_argument("--run", required=True, type=Path)
    for name, help_text in (
        ("check", "audit one category or verify the complete dataset"),
        ("run", "run one category, shot and seed; export panels"),
        ("benchmark", "resume the full 1/2/4-shot x five-seed grid"),
        ("aggregate", "verify existing runs and summarize the full grid"),
        ("replay", "replay a saved manifest with its resolved config"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--root", required=True, type=Path, help="directory containing categories"
        )
        if name == "replay":
            cmd.add_argument("--manifest", type=Path, required=True)
        else:
            cmd.add_argument("--config", type=Path, required=True)
        if name != "check":
            cmd.add_argument("--output", type=Path, default=Path("results"))
        if name in ("check", "run"):
            cmd.add_argument("--category", required=name == "run")
        if name == "run":
            cmd.add_argument("--k", type=int, choices=SHOTS, required=True)
            cmd.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            from .artifacts import runtime_info
            from .config import protocol_for

            cfg = read_config(args.config)
            print(json.dumps({**runtime_info(cfg), "protocol": protocol_for(cfg)}, indent=2))
            return 0
        if args.command == "verify":
            print(json.dumps(verify_run(args.run), indent=2))
            return 0
        manifest = None
        if args.command == "replay":
            from .config import Config

            manifest = json.loads(args.manifest.read_text())
            from .config import protocol_for

            saved_config = json.loads(args.manifest.with_name("config.json").read_text())
            cfg = Config.model_validate(
                saved_config["config"]
            )
            if saved_config.get("protocol") != protocol_for(cfg):
                raise ValueError("Manifest uses a different protocol; it cannot be replayed by this evaluator")
            args.category, args.k, args.seed = (
                manifest[key] for key in ("category", "k", "seed")
            )
        else:
            cfg = read_config(args.config)
        if args.command == "check":
            names = (args.category,) if args.category else categories(cfg.dataset)
            samples = [s for c in names for s in load(args.root, cfg.dataset, c)]
            info = audit(samples)
            if not args.category:
                info["benchmark"] = check_counts(cfg.dataset, samples)
            print(json.dumps(info, indent=2))
            return 0 if args.category or info["benchmark"]["matches"] else 1
        if args.command in ("run", "replay"):
            if args.k not in SHOTS or not 0 <= args.seed < 2**32:
                parser.error("expected k in {1,2,4} and seed in [0, 2^32)")
            result = execute(
                cfg,
                args.root,
                args.output,
                (args.category, args.k, args.seed),
                replay=manifest,
            )
            print(result["folder"])
            for name, value in result["metrics"].items():
                print(f"{name}: {value * 100:.3f}%")
            return 0
        report = execute(
            cfg, args.root, args.output, report_only=args.command == "aggregate"
        )
        for shot, item in report.items():
            if item["complete"]:
                for metric, stats in item["summary_percent"].items():
                    print(
                        f"{shot}-shot {metric}: {stats['mean']:.3f} ± {stats['std']:.3f}%"
                    )
            else:
                print(
                    f"{shot}-shot incomplete: {len(item['missing'])} missing or invalid"
                )
        print(args.output / cfg.dataset / cfg.method / "summary.json")
        return 0 if all(item["complete"] for item in report.values()) else 1
    except (KeyError, ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
