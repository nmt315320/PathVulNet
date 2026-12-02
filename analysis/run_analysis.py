# run_analysis.py
import os
import sys
from config import PROJECT_ROOT, DATA_DIR, RESULT_DIR, check_paths

os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

# 检查文件是否存在
check_paths()

# 设置环境变量供子模块使用
os.environ['PROJECT_ROOT'] = PROJECT_ROOT
os.environ['DATA_DIR'] = DATA_DIR
os.environ['RESULT_DIR'] = RESULT_DIR

def run_all():
    # 确保结果目录存在
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULT_DIR, 'figures'), exist_ok=True)
    
    print("=" * 60)
    print("Running full analysis pipeline")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data dir: {DATA_DIR}")
    print(f"Result dir: {RESULT_DIR}")
    print("=" * 60)
    
    # 1. 合成致死网络
    print("\n[1/4] Running synthetic lethality network analysis...")
    try:
        from analysis.se_network import main as se_main
        se_main()
    except Exception as e:
        print(f"Error in SE network: {e}")
        import traceback
        traceback.print_exc()
    
    # ... 其他模块类似 ...

if __name__ == '__main__':
    run_all()