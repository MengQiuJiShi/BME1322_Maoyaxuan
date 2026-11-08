"""Run from Homework3: python assignment3/main.py. All data obtained via public API."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from glucose_env import GlucoseEnv
from model_based import ModelBasedAgent
from q_learning import QLearningAgent

ROOT=Path(__file__).resolve().parent
FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
STATES=[f'B{i}' for i in range(1,10)]
ACTIONS=['w','g','i1','i2']

def collect():
    data=[]
    for i in range(2000):
        env=GlucoseEnv(seed=2026+i); rng=random.Random(9026+i)
        s=env.reset(); episode=[]
        for t in range(200):
            a=rng.choice(ACTIONS); ns,r,done,_=env.step(a)
            episode.append((s,a,r,ns,done)); s=ns
            if done: break
        data.append(episode)
    return data

def evaluate(agent):
    returns=[]; target=0; steps=0; failures=0
    for i in range(500):
        env=GlucoseEnv(seed=100000+i); s=env.reset(); total=0
        for t in range(200):
            ns,r,done,_=env.step(agent.get_policy(s))
            total+=r; target+=ns=='B3'; steps+=1; s=ns
            if done:
                failures+=ns=='B1'; break
        returns.append(total)
    return np.mean(returns),target/steps,failures/500,np.std(returns,ddof=1)/np.sqrt(500)

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])

def main():
    data=collect(); models=[]; metrics=[]
    for budget in [500,1000,2000]:
        a=ModelBasedAgent(STATES,ACTIONS); a.learn_model(data[:budget]); a.run_value_iteration()
        models.append(a); metrics.append((f'Model {budget}',*evaluate(a)))
    mb=models[-1]; q=QLearningAgent(STATES,ACTIONS); q.learn(data)
    metrics.append(('Q 2000',*evaluate(q)))
    print(metrics,flush=True)
    fig,ax=plt.subplots(figsize=(8,4)); ax.hist(mb.counts.ravel(),bins=12,edgecolor='white')
    ax.set(xlabel='Visits per state-action pair',ylabel='Number of pairs',title='Coverage of 2000 random episodes')
    fig.tight_layout(); fig.savefig(FIG/'visits.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar([x[0] for x in metrics],[x[1] for x in metrics],yerr=[1.96*x[4] for x in metrics],capsize=4)
    ax.set(ylabel='Undiscounted episode return',title='Evaluation on 500 episodes (95% normal intervals)')
    fig.tight_layout(); fig.savefig(FIG/'evaluation.png',dpi=180); plt.close(fig)
    curves={}
    for mode in ['fixed','decay']:
        runs=[]
        for seed in range(5):
            ag=QLearningAgent(STATES,ACTIONS,seed=seed); env=GlucoseEnv(seed=200000+seed); rewards=[]
            for ep in range(2000):
                s=env.reset(); total=0
                for t in range(200):
                    action=ag.choose_action(s); ns,r,done,_=env.step(action)
                    ag.update(s,action,r,ns,done); s=ns; total+=r
                    if done: break
                rewards.append(total)
                if mode=='decay': ag.epsilon=max(ag.epsilon_min,ag.epsilon*ag.epsilon_decay)
            runs.append(np.convolve(rewards,np.ones(50)/50,mode='valid'))
        curves[mode]=np.array(runs)
        print('Online experiment:',mode,flush=True)
    fig,ax=plt.subplots(figsize=(9,4))
    for mode, values in curves.items():
        mean=values.mean(axis=0); sd=values.std(axis=0,ddof=1); x=np.arange(50,2001)
        ax.plot(x,mean,label=mode); ax.fill_between(x,mean-sd,mean+sd,alpha=.18)
    ax.set(xlabel='Training episode',ylabel='50-episode moving mean return',title='Online exploration: mean ± SD across five seeds'); ax.legend()
    fig.tight_layout(); fig.savefig(FIG/'exploration.png',dpi=180); plt.close(fig)
    agree=sum(mb.get_policy(s)==q.get_policy(s) for s in STATES[1:])/8
    mismatch=[s for s in STATES[1:] if mb.get_policy(s)!=q.get_policy(s)]
    sparse=[(s,a,int(mb.counts[i,j])) for i,s in enumerate(STATES) for j,a in enumerate(ACTIONS) if mb.counts[i,j]<50]
    policy=table(['State','Model policy','V','Q policy'],[(s,mb.get_policy(s),f'{mb.get_value(s):.4f}',q.get_policy(s)) for s in STATES])
    qtable=table(['State']+ACTIONS,[(s,*[f'{q.get_q_value(s,a):.4f}' for a in ACTIONS]) for s in STATES])
    performance=table(['Method / episodes','Mean return','B3 time fraction','B1 termination rate','Return SE'],[(name,*[f'{v:.4f}' for v in vals]) for name,*vals in metrics])
    coverage=table(['State']+ACTIONS,[(s,*mb.counts[i].tolist()) for i,s in enumerate(STATES)])
    focus=mismatch[0] if mismatch else 'B4'
    report=f'''# 血糖调控智能体实验报告

## 1. 总体设计与复现
两条路线共享固定种子采集的2000条均匀随机策略轨迹。模型路线统计经验转移和奖励，再做同步价值迭代；Q路线以默认学习率0.5按原顺序仅遍历数据一次，不采样动作。算法仅使用五元组，不读取环境内部变量或真实表。所有实验通过 reset/step 交互完成。
在包含课程 glucose_env.py 的上级目录运行 `python assignment3/main.py`；依赖见 requirements.txt。采集环境种子2026+i，独立动作种子9026+i，评估种子100000+i，在线种子200000至200004，在线动作种子0至4。每次运行重新生成全部图表与报告。

## 2. Part A：经验模型与规划
使用整数计数 N(s,a,s') / N(s,a)，奖励用累计奖励除以访问次数。未访问组合设均匀转移、零奖励：这是无信息回退规则，不代表真实动力学，也可能产生乐观偏差。价值迭代每轮从旧V计算所有新V，最大变化小于1e-4或达到1000轮停止；本次用了{mb.iterations}轮。策略按 w,g,i1,i2 顺序打破平局。

终止处理：进入B1仍获得当步奖励，但不续接未来价值；从reset返回B1仍可采取动作。因此不把B1整行价值强行置零。实现另估计 C(s,a,s')=N(s,a,s',done=False)/N(s,a)，用 R+γCV 规划；get_transition返回未删终止样本的完整P。这等价于给终止事件设置零价值吸收后继。时间上限产生的done也不续接，与Q更新保持一致；这是对未加入时间变量的近似。

{policy}

### 访问覆盖
![访问次数分布](figures/visits.png)

{coverage}

低于50次的组合（操作性稀疏标准）为：{sparse}。高血糖区往往覆盖较弱；直方图只展示分布，上表定位具体组合。

### 消融与统一评估
每个策略评估500条轨迹，每条最多200步。回报直接累加，不折扣；B3比例是所有动作后状态为B3的总步数除以总步数，包含终止步，不包含reset；B1率只统计动作后进入B1。各策略使用相同环境初始种子，动作不同仍会造成轨迹分化。

{performance}

![性能与消融](figures/evaluation.png)

增加数据通常降低经验估计方差，但策略和性能不必单调改善：随机样本、离散状态聚合与安全终止都会影响结果。误差条表示跨500条独立种子轨迹的回报均值近似95%区间，而非训练数据不确定性。

## 3. Part B：Q-Learning及对比
Q表初始化为零。每步 target=r（done）或 r+0.9 max Q(s',a')，再以 Q←Q+0.5(target−Q) 更新。learn按给定顺序调用update，不改变epsilon，也不做额外回放。

{qtable}

在B2至B9上的策略一致率为 {agree:.1%}；不一致状态为 {mismatch}。B1单独列出是因为reset可能返回该状态，但不纳入要求的非终止状态一致率。
以{focus}为例，模型路线选{mb.get_policy(focus)}，Q路线选{q.get_policy(focus)}。模型通过完整经验后继分布传播价值，Q路线最后的若干随机样本在固定0.5学习率下影响较大，且只做一遍更新，所以可能出现不同动作。该解释是合理机制，不能单凭一次实验认定误差来自哪一项。胰岛素动作的即时成本与进入低血糖终止状态的风险，需要同减少高血糖损失的收益共同权衡。

### 附加在线探索实验
固定epsilon=0.3对比每回合衰减epsilon=max(0.05,epsilon×0.995)，每种设置5个随机种子、每个2000回合，滑窗50。阴影表示5个种子间标准差，不是置信区间。

![在线探索](figures/exploration.png)

固定探索末尾50回合均值为 {curves['fixed'][:,-1].mean():.3f}，衰减探索为 {curves['decay'][:,-1].mean():.3f}。衰减通常减少后期随机危险动作的即时损失；固定探索持续收集不同动作经验，但承担持续探索代价。这些是行为策略训练回报，不能与上方纯贪心评估混同。未获得真实最优基准，因此不能将曲线差值称为严格累计Regret。

### 收敛三条件
有限预算不能保证所有状态动作无限充分访问，尤其罕见高血糖区。固定alpha=0.5不满足经典随机逼近的学习率平方可和条件，故不保证精确收敛；其优点是能继续响应样本。gamma=0.9小于1且奖励有界满足折扣条件，但还需要状态表示具有合适的马尔可夫性质。真实连续血糖和进餐残留被离散状态隐藏，导致聚合状态存在部分可观测性，因此理论保证不能直接照搬。

## 4. 讨论与反思
实现中的主要难点是区分reset处的B1和动作后进入B1，以及公平定义时间比例与终止率。共享数据、评估种子和指标定义减少了比较歧义。小型状态空间中经验模型可重复规划并高效传播价值；模型误设或状态空间很大时，直接估值可避免存储完整转移张量，但依赖覆盖与更新方案。可进一步用多数据种子、访问次数衰减学习率、时间增强状态和历史特征检验稳健性，再考虑函数逼近。这里仅比较教学模拟器，不形成真实治疗建议。

## 5. 工具与资料声明
依据课程提供的作业讲义、glucose_env.py公开交互接口与sanity_check.py接口协议实现；未使用现成强化学习或规划库。使用OpenAI Codex（GPT-6）辅助完成。
'''
    (ROOT/'report.md').write_text(report,encoding='utf-8')
    (ROOT/'analysis.md').write_text(f'''# 简答

1. 稀疏访问同时影响两种路线，不能仅凭算法名称断定谁总更敏感。本次模型路线可利用经验后继分布重复规划，但稀疏组合的概率误差也会传播。而Q路线仅单遍更新且alpha=0.5，少量样本与访问顺序对最终值影响明显。因此在本实验中直接学Q可能更受有限更新次数影响，具体程度仍需多训练种子验证。

2. 本次不一致状态为{mismatch}，例如{focus}：模型路线选{mb.get_policy(focus)}，Q路线选{q.get_policy(focus)}。模型路线将全部经验平均后反复传播价值，Q路线按顺序用带噪声的单步目标更新。固定学习率使末期样本影响较大，可能引起策略差异。该解释不排除模型估计误差和覆盖不足；完整数值见report.md。
''',encoding='utf-8')

if __name__=='__main__':
    main()
