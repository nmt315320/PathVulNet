# run_analysis.py
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_all():
    """运行所有分析模块"""
    print("=" * 60)
    print("Running full analysis pipeline")
    print("=" * 60)
    
    # 1. 合成致死网络
    print("\n[1/4] Running synthetic lethality network analysis...")
    try:
        from analysis.se_network import main as se_main
        se_main()
    except Exception as e:
        print(f"Error in SE network: {e}")
    
    # 2. 虚拟 CRISPR 筛选
    print("\n[2/4] Running virtual CRISPR screen...")
    try:
        from analysis.virtual_crispr import main as crispr_main
        crispr_main()
    except Exception as e:
        print(f"Error in virtual CRISPR: {e}")
    
    # 3. 通路归因分析
    print("\n[3/4] Running pathway attribution...")
    try:
        from analysis.pathway_attribution import main as attr_main
        attr_main()
    except Exception as e:
        print(f"Error in pathway attribution: {e}")
    
    # 4. 通路交互网络
    print("\n[4/4] Running pathway interaction network...")
    try:
        from analysis.pathway_interaction import main as inter_main
        inter_main()
    except Exception as e:
        print(f"Error in pathway interaction: {e}")
    
    print("\n" + "=" * 60)
    print("All analysis completed!")
    print("Results saved in ../result/")
    print("=" * 60)

if __name__ == '__main__':
    # 创建结果目录
    os.makedirs('../result', exist_ok=True)
    os.makedirs('../result/figures', exist_ok=True)
    
    run_all()