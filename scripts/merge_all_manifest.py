"""独立工具: 重新合并所有视频的 manifest 成 all_manifest.jsonl。
用法: python merge_all_manifest.py
当中途有人工审核卡点、pipeline 没跑到汇总时,手动跑这个。"""
from pathlib import Path
from utils import get_project_root, load_config
from pipeline import merge_tts_manifests

if __name__ == "__main__":
    config = load_config()
    root = get_project_root(config)
    merge_tts_manifests(config, root)
