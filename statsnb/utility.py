from scipy import stats
import inspect

def get_all_continuous_distributions():
    """获取所有连续分布的名称"""
    distributions = []

    for name in dir(stats):
        obj = getattr(stats, name)
        # 检查是否是 rv_continuous 的实例
        if isinstance(obj, stats.rv_continuous):
            distributions.append(name)

    return sorted(distributions)

def check_mm_support(dist_name):
    """检查分布是否支持 Method of Moments"""
    try:
        dist = getattr(stats, dist_name)
        # 检查 fit 方法的签名
        sig = inspect.signature(dist.fit)
        # 检查是否有 method 参数
        if 'method' in sig.parameters:
            return True
    except:
        return False
    return False

# 获取列表
cont_dists = get_all_continuous_distributions()
print(cont_dists)
mm_support_dists=[]
for dist in cont_dists:
    if check_mm_support(dist):
        mm_support_dists.append(dist)
print(mm_support_dists)
