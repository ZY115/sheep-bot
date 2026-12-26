"""离线重建或小规模检查训练流程。只在新目录里生成文件，不覆盖正在使用的网络。"""
from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
SOLVER = HERE.parents[1] / "solver"
CXX = ["clang++", "-O3", "-ffast-math", "-march=native", "-std=c++20", "-Wall", "-Wextra", "-Werror"]


def run(folder, *args):
    print("+", *(str(p) for p in args), flush=True)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([str(p) for p in args], cwd=folder, env=env, check=True)


def show(file, reference):
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    match = digest == hashlib.sha256(reference.read_bytes()).hexdigest()
    print(file.name, digest, "与发布版一致" if match else "与发布版不同", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="新建目录")
    parser.add_argument("--quick", action="store_true", help="仅核对执行流程，不用于复现权重")
    parser.add_argument("--verify", action="store_true", help="核对完整训练结果，不容许浮点差异")
    args = parser.parse_args()
    if args.quick and args.verify:
        parser.error("小规模流程的训练量与正式版本不同")
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    for f in list(SOLVER.glob("*.hpp")) + list(HERE.glob("*.hpp")) + list(HERE.glob("*.cpp")) + [HERE / "back.inc"]:
        shutil.copyfile(f,work/f.name)
    # 恢复生成样本时使用的模拟内核。补丁只改动新目录下的一份副本。
    run(work, "patch", "-s", "-f", "-p0", "-i", HERE/"core-training.patch")
    def compile_one(stem):
        run(work, *CXX, "-I.", stem+".cpp", "-o", stem)
    compile_one("generate-risk")
    run(work, "./generate-risk", 1200 if args.quick else 75000, "train.f32")
    run(work, sys.executable, "-B", HERE/"train-risk.py", "train.f32", "threat-weights.inc")
    compile_one("long")
    episodes = 5 if args.quick else 12500
    run(work, "./long", episodes, 32, "actor")
    shutil.copyfile(work/f"actor-{episodes}.inc",work/"reveal-weights.inc")
    compile_one("duel")
    steps = 3 if args.quick else 20000
    run(work, "./duel", steps, 2, SOLVER/"net.bin", "duel-")
    if args.quick or CHOSEN.startswith("pursue-"):
        compile_one("pursue")
        run(work, "./pursue", 3 if args.quick else 72000, 2, f"duel-{steps}.bin", "pursue-")
    if args.quick:
        print("已完成小规模离线训练流程检查。")
        return
    pairs = [(work/"threat-weights.inc", SOLVER/"threat-weights.inc"),
             (work/"reveal-weights.inc", HERE/"reveal-weights.inc"),
             (work/(CHOSEN+".bin"), SOLVER/"blind.bin")]
    for f, ref in pairs:
        show(f, ref)
    if args.verify and not all(f.read_bytes() == ref.read_bytes() for f,ref in pairs):
        sys.exit("训练结果与发布文件不同，请核对编译器、代码、处理器和线性代数库。")


CHOSEN = "duel-5000"
if __name__ == "__main__":
    main()
