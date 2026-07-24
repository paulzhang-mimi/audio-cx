#!/usr/bin/env python3
"""audio-cx — 视频角色语音提取 → TTS 训练数据 CLI。

用法:
    PY=/root/miniconda3/envs/audio_extract/bin/python
    $PY scripts/cli.py process 01
    $PY scripts/cli.py separate 03
    $PY scripts/cli.py status
    $PY scripts/cli.py validate 01

子命令:
    process      全流程(或分步)处理视频/音频
    separate     抽音轨 + 去伴奏 + 去噪 (s1→s1b→s1c)
    transcribe   转写 (s2)
    diarize      说话人分离 (s3)
    match        声纹比对锁定目标 (s4)
    review       导出审核文件 (s4b)
    slice        切片 + 响度匹配 (s5→s6)
    export       导出训练集 (s7)
    validate     质量校验 (s8)
    status       查看处理进度
    clean        清理产物
"""

from __future__ import annotations

import sys
from pathlib import Path

# 确保 scripts/ 在 sys.path 中(用于 import utils, pipeline, exporters)
_scripts_dir = Path(__file__).resolve().parent
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))

import typer

app = typer.Typer(
    name="audio-cx",
    help="视频角色语音提取 → TTS 训练数据",
    no_args_is_help=True,
)


def _get_config():
    from utils import load_config
    return load_config()


def _get_root():
    from utils import get_project_root
    return get_project_root(None)


def _make_engine(config: dict, root: Path):
    from pipeline.engine import PipelineEngine

    # 导入所有阶段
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

    # 按配置选择 ASR 引擎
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
    return PipelineEngine(stages, config, root)


def _resolve_name(name: str, config: dict, root: Path) -> str | None:
    """解析视频名(stem) -> 确认 work 目录存在或视频文件存在。"""
    work_root = root / config["paths"]["work_dir"]
    videos_dir = root / config["paths"]["videos_dir"]
    video_exts = config["paths"]["video_extensions"]

    # 检查 work 目录
    if (work_root / name).exists():
        return name
    # 检查视频文件
    for ext in video_exts:
        if (videos_dir / f"{name}{ext}").exists():
            return name
    return None


@app.command()
def process(
    video: str = typer.Option(None, "--video", "-v", help="视频名(stem)或路径"),
    audio: str = typer.Option(None, "--audio", "-a", help="裸音频路径"),
    name: str = typer.Option(None, "--name", "-n", help="work 目录名(--audio 模式)"),
    force_stage: float = typer.Option(None, "--force-stage", "-f",
                                       help="强制从指定阶段重跑(1/1.5/2/3/4/4.5/5/6/7/8)"),
    from_stage: float = typer.Option(None, "--from", help="从指定阶段开始跑"),
    to_stage: float = typer.Option(None, "--to", help="跑到指定阶段为止"),
):
    """全流程(或分步)处理视频/音频。

    示例:
        audio-cx process -v 01
        audio-cx process -a voice.mp3 -n clip01
        audio-cx process -v 01 --from 2 --to 4
    """
    import subprocess

    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)

    video_exts = config["paths"]["video_extensions"]
    audio_exts = config["paths"]["audio_extensions"]
    videos_dir = root / config["paths"]["videos_dir"]
    work_root = root / config["paths"]["work_dir"]

    # --audio 模式
    if audio:
        audio_path = Path(audio)
        if not audio_path.is_absolute():
            audio_path = root / audio_path
        if not audio_path.exists():
            typer.echo(f"错误: 找不到音频文件: {audio}")
            raise typer.Exit(1)

        work_name = name or audio_path.stem
        work_dir = work_root / work_name
        work_dir.mkdir(parents=True, exist_ok=True)
        out_wav = work_dir / "audio.wav"

        if not out_wav.exists():
            sr = config["audio"]["sample_rate"]
            ch = config["audio"]["channels"]
            typer.echo(f"[audio] 转码 {audio_path.name} -> {work_name}/audio.wav ({sr}Hz mono) ...")
            r = subprocess.run(
                ["ffmpeg", "-y", "-i", str(audio_path),
                 "-vn", "-ac", str(ch), "-ar", str(sr),
                 "-c:a", "pcm_s16le", str(out_wav)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if r.returncode != 0:
                typer.echo(f"转码失败: {r.stderr[-300:]}")
                raise typer.Exit(2)
            typer.echo(f"[audio] 转码完成")
        else:
            typer.echo(f"[audio] {out_wav} 已存在,跳过转码")

        force_val = force_stage
        if force_val is not None and force_val < 1.5:
            force_val = 1.5

        ctx = _make_ctx(work_name, config, root, force_val)
        _filter_stages(engine, from_stage, to_stage)
        results = engine.run(ctx)
        _print_results(results, work_name)
        return

    # --video 模式
    if video:
        vname = _resolve_name(video, config, root)
        if vname is None:
            # 检查是否是文件路径
            vpath = Path(video)
            if not vpath.is_absolute():
                vpath = root / vpath
            if vpath.exists():
                vname = vpath.stem
            else:
                typer.echo(f"错误: 找不到视频或 work 产物: {video}")
                raise typer.Exit(1)

        ctx = _make_ctx(vname, config, root, force_stage)
        _filter_stages(engine, from_stage, to_stage)
        results = engine.run(ctx)
        _print_results(results, vname)
        return

    # 默认: 处理所有视频
    video_files = []
    if videos_dir.exists():
        for p in videos_dir.iterdir():
            if p.is_file() and p.suffix.lower() in video_exts:
                video_files.append(p)
    if not video_files:
        # 从 work 目录恢复
        if work_root.exists():
            for d in work_root.iterdir():
                if d.is_dir() and (d / "audio.wav").exists():
                    video_files.append(d)
    if not video_files:
        typer.echo("无视频或 work 产物可处理")
        raise typer.Exit(1)

    summaries = []
    for v in sorted(video_files):
        vname = v.stem if v.is_file() else v.name
        typer.echo(f"\n===== 处理 {vname} =====")
        ctx = _make_ctx(vname, config, root, force_stage)
        _filter_stages(engine, from_stage, to_stage)
        results = engine.run(ctx)
        summaries.append((vname, results))
        _print_results(results, vname)

    # 合并清单
    failures = [(n, r) for n, r in summaries
                if any(not res.ok and not res.needs_review for res in r)]
    pending = [(n, r) for n, r in summaries
               if any(res.needs_review for res in r)]

    if not failures:
        if not pending and config["output"].get("mode", "tts") == "tts":
            from merge_manifests import merge_tts_manifests_standalone
            merge_tts_manifests_standalone(config, root)

    if pending:
        typer.echo(f"\n{len(pending)} 个视频待人工审核:")
        for vn, _ in pending:
            typer.echo(f"  - {vn}: 审核完后重跑 pipeline")
    if failures:
        raise typer.Exit(1)


@app.command()
def separate(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
):
    """抽音轨 + 去伴奏 + 去噪 (s1 → s1b → s1c)"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    ctx = _make_ctx(vname, config, root)
    _keep_stages(engine, ["s1", "s1b", "s1c"])
    results = engine.run(ctx)
    _print_results(results, vname)


@app.command()
def transcribe(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
):
    """Whisper 转写 (s2)"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    ctx = _make_ctx(vname, config, root)
    _keep_stages(engine, ["s2"])
    results = engine.run(ctx)
    _print_results(results, vname)


@app.command()
def diarize(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
):
    """说话人分离 (s3)"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    ctx = _make_ctx(vname, config, root)
    _keep_stages(engine, ["s3"])
    results = engine.run(ctx)
    _print_results(results, vname)


@app.command()
def match(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
):
    """声纹比对锁定目标角色 (s4)"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    ctx = _make_ctx(vname, config, root)
    _keep_stages(engine, ["s4"])
    results = engine.run(ctx)
    _print_results(results, vname)


@app.command()
def review(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
    format: str = typer.Option(None, "--format", help="审核格式: wav_csv 或 audacity"),
):
    """导出审核文件 (s4b)"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    ctx = _make_ctx(vname, config, root)
    if format:
        ctx.config.setdefault("review", {})["format"] = format
    _keep_stages(engine, ["s4b"])
    results = engine.run(ctx)
    _print_results(results, vname)


@app.command()
def slice(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
):
    """切片 + 响度匹配 (s5 → s6)"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    ctx = _make_ctx(vname, config, root)
    _keep_stages(engine, ["s5", "s6"])
    results = engine.run(ctx)
    _print_results(results, vname)


@app.command()
def export(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
    model: str = typer.Option(None, "--model", "-m", help="只导出指定模型(qwen/fish)"),
):
    """导出训练集 (s7)"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    if model:
        config.setdefault("export", {})["models"] = [model]
    ctx = _make_ctx(vname, config, root)
    _keep_stages(engine, ["s7"])
    results = engine.run(ctx)
    _print_results(results, vname)


@app.command()
def validate(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
):
    """质量校验 (s8) — 检查静音/削波/文本异常/重复片段"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)
    vname = _resolve_or_die(name, config, root)

    ctx = _make_ctx(vname, config, root)
    _keep_stages(engine, ["s8"])
    results = engine.run(ctx)
    _print_results(results, vname)

    # 打印校验报告摘要
    report_path = ctx.out_dir / "quality_report.json"
    if report_path.exists():
        import json
        report = json.loads(report_path.read_text())
        summary = report.get("summary", {})
        total = report["total_clips"]
        n_issues = report["issues_found"]
        if n_issues == 0:
            typer.echo(f"\n✅ 全部 {total} 个片段通过质量校验")
        else:
            typer.echo(f"\n⚠️  {n_issues}/{total} 个片段有问题:")
            for k, v in summary.items():
                if v > 0:
                    typer.echo(f"  - {k}: {v}")
            typer.echo(f"  详细: {report_path}")
            typer.echo(f"  CSV:  {ctx.out_dir / 'quality.csv'}")


@app.command()
def status(
    name: str = typer.Option(None, "--video", "-v", help="查看指定视频(不指定则列出所有)"),
):
    """查看处理进度"""
    config = _get_config()
    root = _get_root()
    engine = _make_engine(config, root)

    work_root = root / config["paths"]["work_dir"]
    if not work_root.exists():
        typer.echo("无 work/ 目录")
        return

    targets = sorted(d for d in work_root.iterdir() if d.is_dir())
    if name:
        targets = [d for d in targets if d.name == name]

    for vdir in targets:
        ctx = _make_ctx(vdir.name, config, root)
        st = engine.status(ctx)
        done_count = sum(1 for s in st["stages"].values() if s["done"])
        total_stages = len(st["stages"])
        bar = "█" * done_count + "░" * (total_stages - done_count)
        review_mark = " [待审核]" if not st["review_done"] else ""
        typer.echo(f"\n{vdir.name} [{bar}] {done_count}/{total_stages}{review_mark}")
        for stage_name, info in st["stages"].items():
            icon = "✅" if info["done"] else "⬜"
            typer.echo(f"  {icon} {stage_name}: {info['description']}")


@app.command()
def clean(
    name: str = typer.Argument(..., help="视频名(stem)或 work 目录名"),
    stage: float = typer.Option(None, "--stage", "-s", help="只清理指定阶段及之后的产物"),
):
    """清理产物"""
    config = _get_config()
    root = _get_root()
    vname = _resolve_or_die(name, config, root)

    vdir = root / config["paths"]["work_dir"] / vname
    out_dir = root / config["paths"]["output_dir"] / vname

    if stage is not None:
        # 清理指定阶段及之后的产物
        stage_markers = {
            1: ["audio.wav"],
            1.5: ["vocals.wav"],
            1.7: ["denoise_done.flag"],
            2: ["transcript.json"],
            3: ["diarization.json"],
            4: ["target_segments.json"],
            4.5: ["review.csv", "review.wav", "review_full.wav", "review_audacity.txt", "review.done"],
            5: ["manifest.jsonl"],
            6: ["loudness_done.flag"],
            7: ["export_done.flag"],
            8: ["quality_report.json", "quality.csv"],
        }
        for s_num, markers in stage_markers.items():
            if s_num >= stage:
                for m in markers:
                    # 修改: s5+ 的标记在 out_dir
                    target_dir = out_dir if s_num >= 5 else vdir
                    p = target_dir / m
                    if p.exists():
                        p.unlink()
                        typer.echo(f"  已删除: {p.relative_to(root)}")
                # 也清理 clips 目录
                if s_num == 5:
                    clips = out_dir / "clips"
                    if clips.exists():
                        import shutil
                        shutil.rmtree(clips)
                        typer.echo(f"  已删除: {clips.relative_to(root)}/")
                if s_num == 7:
                    datasets = out_dir / "datasets"
                    if datasets.exists():
                        import shutil
                        shutil.rmtree(datasets)
                        typer.echo(f"  已删除: {datasets.relative_to(root)}/")
    else:
        typer.echo(f"清理 {vname} 的所有产物...")
        import shutil
        for d in [vdir, out_dir]:
            if d.exists():
                shutil.rmtree(d)
                typer.echo(f"  已删除: {d.relative_to(root)}")

    typer.echo("完成")


# ---- helpers ----

def _make_ctx(vname: str, config: dict, root: Path, force_stage: float | None = None):
    from pipeline.engine import PipelineContext
    from pipeline.logging_setup import setup_logging
    work_root = root / config["paths"]["work_dir"]            # work/(不含 vname)
    work_dir = work_root / vname                              # work/<vname>/
    out_dir = root / config["paths"]["output_dir"] / vname
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 配置 logging: 控制台 INFO + 写 work/<vname>/pipeline.log (DEBUG, 含 traceback)。
    # 注意传 work_root(不含 vname), setup_logging 内部再拼 video_name。
    setup_logging(video_name=vname, work_dir=work_root)
    return PipelineContext(
        video_name=vname, vdir=work_dir, out_dir=out_dir,
        config=config, root=root, force_stage=force_stage,
    )


def _resolve_or_die(name: str, config: dict, root: Path) -> str:
    vname = _resolve_name(name, config, root)
    if vname is None:
        typer.echo(f"错误: 找不到 {name}")
        raise typer.Exit(1)
    return vname


def _keep_stages(engine, names: list[str]):
    """只保留指定阶段,移除其余。"""
    engine.stages = [s for s in engine.stages if s.name in names]


def _filter_stages(engine, from_stage: float | None, to_stage: float | None):
    """按 --from/--to 过滤阶段。"""
    if from_stage is not None:
        engine.stages = [s for s in engine.stages if s.stage_number >= from_stage]
    if to_stage is not None:
        engine.stages = [s for s in engine.stages if s.stage_number <= to_stage]


def _print_results(results, vname: str):
    ok_count = sum(1 for r in results if r.ok)
    typer.echo(f"[{vname}] {ok_count}/{len(results)} 阶段完成")


def main():
    app()


if __name__ == "__main__":
    main()
