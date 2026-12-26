"""只读取本机已有的完整测试组，不启动任何模拟或设备。"""
from summary import HERE, comparison, random_games, read
import sys

if __name__ == "__main__":
    if not __debug__:
        sys.exit("请开启 Python 断言")
    for label, title in (("confirm","主测试"),("broader","额外测试")):
        comparison(label, title)
    if (HERE/"results"/"summary.uniform.csv").exists():
        random_games()
    for label, title in (("speed","固定基础推演"),("clock","20 毫秒基础预算")):
        if (HERE/"results"/f"summary.{label}.csv").exists():
            results = read(label,("base","cold"))["all"]
            print(f"{title}，每张 {results['base']['ms_card']:.2f} → {results['cold']['ms_card']:.2f} 毫秒")
    if (HERE/"results"/"summary.practical.csv").exists():
        from practical import load_results, records
        print("默认时间预算下补测 576 局")
        load_results(records(),HERE/"results")
