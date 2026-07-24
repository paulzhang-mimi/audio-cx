"""重新生成 all_manifest.jsonl,合并所有视频的 qwen manifest。
调整 audio 路径为 <video>/clips/xxx.wav 形式。

独立脚本 + 可被导入的函数(供 cli.py 调用)。
"""
import json
from pathlib import Path


def merge_tts_manifests_standalone(config: dict, root: Path) -> Path | None:
    """合并所有视频的 manifest 为一个总清单。

    优先 datasets/qwen/manifest.jsonl (s7 导出),回退 manifest.jsonl (s5)。
    """
    output_dir = root / config["paths"]["output_dir"]
    manifests = sorted(output_dir.glob("*/datasets/qwen/manifest.jsonl"))
    if not manifests:
        manifests = sorted(output_dir.glob("*/manifest.jsonl"))
    if not manifests:
        return None

    total = 0
    out = output_dir / "all_manifest.jsonl"
    with open(out, "w", encoding="utf-8") as fout:
        for m in manifests:
            video_name = m.relative_to(output_dir).parts[0]
            with open(m, "r", encoding="utf-8") as fin:
                for line in fin:
                    item = json.loads(line)
                    item["audio"] = f"{video_name}/{item['audio']}"
                    fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                    total += 1
    print(f"[tts] 合并清单 -> {out} ({total} 条)")
    return out


if __name__ == "__main__":
    import sys
    from utils import get_project_root, load_config
    config = load_config()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else get_project_root(config)
    merge_tts_manifests_standalone(config, root)
