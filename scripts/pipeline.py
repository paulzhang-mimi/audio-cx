"""总调度: 预检 + 串联全流程 + 断点续传 + 失败隔离 + 跨视频汇总。

这是旧 pipeline.py 的向后兼容版本。所有实际逻辑已迁移到 cli.py + pipeline/ 模块。
本脚本保留旧 CLI 接口,内部委托给新架构。

用法:
    wsl -d Ubuntu /root/miniconda3/envs/audio_extract/bin/python <本脚本> [--video NAME] [--force-stage N]

等价于:
    python scripts/cli.py process -v NAME -f STAGE
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from utils import ensure_dir, get_project_root, load_config


def preflight(config: dict, root: Path) -> None:
    """环境预检。"""
    errors = []
    if subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0:
        errors.append("ffmpeg 不可用")
    if subprocess.run(["ffprobe", "-version"], capture_output=True).returncode != 0:
        errors.append("ffprobe 不可用")
    ref = root / config["paths"]["reference_voice"]
    if not ref.exists():
        errors.append(f"参考音频不存在: {ref}")
    dia_cfg = root / config["paths"]["diarization_config"]
    if not dia_cfg.exists():
        errors.append(f"diarization config 不存在: {dia_cfg}")
    whisper_dir = root / config["paths"]["whisper_model"]
    if not (whisper_dir / "model.bin").exists():
        errors.append(f"whisper model.bin 不存在: {whisper_dir}")
    video_exts = config["paths"]["video_extensions"]
    videos_dir = root / config["paths"]["videos_dir"]
    videos = sorted(p for p in videos_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in video_exts
                    ) if videos_dir.exists() else []
    if not videos:
        print(f"[preflight] 提示: {videos_dir} 下无视频文件(若用 --audio 则正常)")
    else:
        print(f"[preflight] 发现 {len(videos)} 个视频: {[v.name for v in videos]}")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[preflight] GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("[preflight] 警告: GPU 不可用,将用 CPU(很慢)")
    except ImportError:
        errors.append("torch 未安装")
    ensure_dir(root / config["paths"]["work_dir"])
    ensure_dir(root / config["paths"]["output_dir"])
    if errors:
        print("[preflight] 预检失败:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("[preflight] 预检通过")


def main():
    parser = argparse.ArgumentParser(
        description="视频/音频角色语音提取流水线 (向后兼容) — 建议使用 cli.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  pipeline --video 01
  pipeline --audio voice.mp3 --name clip01
  pipeline --video 01 --force-stage 4

提示: 新 CLI 推荐使用 cli.py, 功能更丰富:
  python scripts/cli.py process -v 01
""",
    )
    parser.add_argument("--video", help="视频: stem(01) / 文件名(01.mp4) / 路径")
    parser.add_argument("--audio", help="音频: 文件名或路径(自动转码)")
    parser.add_argument("--name", help="work 目录名(--audio 模式)")
    parser.add_argument("--force-stage", type=float,
                        choices=[1, 1.5, 2, 3, 4, 4.5, 5, 6, 7, 8],
                        help="强制从指定阶段重跑")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)
    preflight(config, root)

    # 委托给 cli.py process
    from cli import process as cli_process
    from typer import Context as _unused  # noqa: verify typer available

    # 构建等效的 cli 参数
    cli_kwargs = {}
    if args.video:
        cli_kwargs["video"] = args.video
    if args.audio:
        cli_kwargs["audio"] = args.audio
        if args.name:
            cli_kwargs["name"] = args.name
    if args.force_stage is not None:
        cli_kwargs["force_stage"] = args.force_stage

    # 直接调用 cli 的 process 函数(不经过 typer 路由)
    from pipeline.engine import PipelineContext
    from pipeline.stages.s1_extract import S1Extract
    from pipeline.stages.s1b_separate import S1bSeparate
    from pipeline.stages.s1c_denoise import S1cDenoise
    from pipeline.stages.s2_sensevoice import S2SenseVoice
    from pipeline.stages.s2_transcribe import S2Whisper
    from pipeline.stages.s3_diarize import S3Diarize
    from pipeline.stages.s4_match import S4Match
    from pipeline.stages.s4b_review import S4bReview
    from pipeline.stages.s5_slice import S5Slice
    from pipeline.stages.s6_loudness import S6Loudness
    from pipeline.stages.s7_export import S7Export
    from pipeline.stages.s8_validate import S8Validate
    from pipeline.engine import PipelineEngine

    asr_engine = config.get("asr", {}).get("engine", "sensevoice")
    if asr_engine == "whisper":
        asr_stage = S2Whisper()
    else:
        asr_stage = S2SenseVoice()

    stages = [
        S1Extract(), S1bSeparate(), S1cDenoise(),
        asr_stage, S3Diarize(), S4Match(),
        S4bReview(), S5Slice(), S6Loudness(),
        S7Export(), S8Validate(),
    ]
    engine = PipelineEngine(stages, config, root)

    video_exts = config["paths"]["video_extensions"]
    audio_exts = config["paths"]["audio_extensions"]
    videos_dir = root / config["paths"]["videos_dir"]
    work_root = root / config["paths"]["work_dir"]

    work_dirs = {p.name: p for p in work_root.iterdir()
                 if p.is_dir() and (p / "audio.wav").exists()
                 } if work_root.exists() else {}

    # --audio 模式
    if args.audio:
        audio_path = Path(args.audio)
        if not audio_path.is_absolute():
            audio_path = root / audio_path
        if not audio_path.exists():
            print(f"[main] 错误: 找不到音频文件: {args.audio}")
            sys.exit(1)
        wname = args.name or audio_path.stem
        wdir = work_root / wname
        wdir.mkdir(parents=True, exist_ok=True)
        out_wav = wdir / "audio.wav"
        if not out_wav.exists():
            sr = config["audio"]["sample_rate"]
            ch = config["audio"]["channels"]
            r = subprocess.run(
                ["ffmpeg", "-y", "-i", str(audio_path),
                 "-vn", "-ac", str(ch), "-ar", str(sr),
                 "-c:a", "pcm_s16le", str(out_wav)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if r.returncode != 0:
                print(f"转码失败: {r.stderr[-300:]}")
                sys.exit(2)
        force_val = args.force_stage
        if force_val is not None and force_val < 1.5:
            force_val = 1.5
        print(f"[main] 音频输入: {audio_path.name} -> {wname}")
        ctx = PipelineContext(video_name=wname, vdir=wdir,
                              out_dir=root / config["paths"]["output_dir"] / wname,
                              config=config, root=root, force_stage=force_val)
        results = engine.run(ctx)
        for r in results:
            if not r.ok:
                print(f"[{wname}] {r.message}")
        return

    # --video 模式
    if args.video:
        vpath = None
        # 按路径找
        p = Path(args.video)
        if p.suffix or "/" in args.video or "\\" in args.video or p.is_absolute():
            full = p if p.is_absolute() else (root / p).resolve()
            if full.exists() and full.is_file():
                vpath = full
            else:
                full2 = (videos_dir / p).resolve()
                if full2.exists() and full2.is_file():
                    vpath = full2
        else:
            for ext in video_exts:
                candidate = videos_dir / f"{args.video}{ext}"
                if candidate.exists():
                    vpath = candidate
                    break

        if vpath is not None:
            vname = vpath.stem
            print(f"[main] 视频文件: {vpath}")
        elif args.video in work_dirs:
            vname = args.video
            print(f"[main] 从 work 产物恢复: {args.video}")
        else:
            print(f"[main] 错误: 找不到视频或 work 产物: {args.video}")
            sys.exit(1)

        ctx = PipelineContext(video_name=vname,
                              vdir=root / config["paths"]["work_dir"] / vname,
                              out_dir=root / config["paths"]["output_dir"] / vname,
                              config=config, root=root,
                              force_stage=args.force_stage)
        print(f"\n===== 处理 {vname} =====")
        results = engine.run(ctx)
        for r in results:
            if not r.ok:
                print(f"[{vname}] {r.message}")
        return

    # 默认: 处理所有视频
    video_files = {p.stem: p for p in videos_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in video_exts
                   } if videos_dir.exists() else {}
    targets = sorted(video_files.values())
    if not targets:
        print("[main] 无视频可处理")
        return

    summaries = []
    for v in targets:
        vname = v.stem
        print(f"\n===== 处理 {vname} =====")
        ctx = PipelineContext(video_name=vname,
                              vdir=root / config["paths"]["work_dir"] / vname,
                              out_dir=root / config["paths"]["output_dir"] / vname,
                              config=config, root=root,
                              force_stage=args.force_stage)
        results = engine.run(ctx)
        summaries.append((vname, results))
        for r in results:
            if not r.ok:
                print(f"[{vname}] {r.message}")

    # 合并清单
    failures = [(n, r) for n, r in summaries
                if any(not res.ok and not res.needs_review for res in r)]
    pending = [(n, r) for n, r in summaries
               if any(res.needs_review for res in r)]

    report = root / config["paths"]["work_dir"] / "failure_report.txt"
    with open(report, "w", encoding="utf-8") as f:
        if failures:
            f.write("失败视频:\n")
            for s in [(n, r) for n, r in summaries if n in {f[0] for f in failures}]:
                for res in [x for x in r if not x.ok]:
                    f.write(f"  {s}: {res.message}\n")
        else:
            f.write("全部成功,无失败。\n")
        if pending:
            f.write("\n待人工审核(正常,非错误):\n")
            for vn, _ in pending:
                f.write(f"  {vn}: 审核后重跑\n")
    print(f"\n[summary] 失败报告 -> {report}")

    if not failures and not pending:
        if config["output"].get("mode", "tts") == "tts":
            from merge_manifests import merge_tts_manifests_standalone
            merge_tts_manifests_standalone(config, root)

    if pending:
        print(f"[summary] {len(pending)} 个视频待人工审核")

    print("\n[done]")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
