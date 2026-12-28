from math import isfinite
# default, min, max, input step, label, description
SPEC={
 'gap':(.2,0,3,.05,'资源间隔 / 秒','不同车辆占用同一资源的最小时间间隔'),
 'weight':(1.,0,10,.25,'最长耗时权重','提高该值会更重视最后一台车完成的时间'),
 'maxwait':(360,0,900,1,'插入等待上限 / 秒','360 为自动模式，41 车及以上初解或互锁恢复困难时最多 900 秒。其他数值使用指定上限，0 仅绕行'),
 'trials':(50,1,200,1,'联合排序次数','确认前预计算时，每档裕量最多尝试的车辆排序数'),
 'preview':(100,1,500,1,'预计算冲突搜索步数','预计算每次局部搜索的步数上限，确认后只优化可行解'),
 'budget':(2000,300,2000,10,'选车预算 / 毫秒','含初选、可行性试算、精简名单和最新快照复核。未验证通过则不冻结'),
 'limit':(900,1,5000,1,'初解搜索步数','首次规划求初解时最多弹出的候选数，不含局部改进'),
 'seconds':(2.25,.25,2.5,.25,'正式搜索预算 / 秒','单次总限时 3 秒，扣除选车耗时并为复验和应用留出余量'),
 'allow_return':(1,0,1,1,'允许经过终点再返回','默认 1，路径最后一步到达原终点才算完成。0 禁止提前经过终点'),
 'rounds':(6,0,30,1,'局部优化轮数','每轮遍历入选车辆，0 表示不压缩等待和比较短路')
}
DEFAULT={k:v[0] for k,v in SPEC.items()}
def checked(raw):
    if isinstance(raw,dict) and 'allow_return' not in raw:raw=dict(raw,allow_return=1)
    if not isinstance(raw,dict) or set(raw)!=set(SPEC):raise ValueError('请提交完整参数')
    for k,(d,lo,hi,step,name,_) in SPEC.items():
        v=raw[k]
        if type(v) not in (int,float) or not lo<=v<=hi or not isfinite(v) or (isinstance(d,int) and type(v)!=int):
            raise ValueError(name+' 超出范围或类型不正确')
    return dict(raw)

