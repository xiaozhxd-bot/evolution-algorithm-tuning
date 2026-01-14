import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from bayes_opt import BayesianOptimization
from typing import Dict, Callable, Tuple

# 配置页面
st.set_page_config(
    page_title="进化算法超参调优平台",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 全局配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# 进化算法实现（完整版本）
def genetic_algorithm(params: Dict, objective_func: Callable) -> float:
    """遗传算法实现"""
    pop_size = int(params.get('pop_size', 50))
    n_generations = int(params.get('n_generations', 100))
    crossover_rate = params.get('crossover_rate', 0.8)
    mutation_rate = params.get('mutation_rate', 0.1)

    dim = 10
    bounds = [(-5.12, 5.12)] * dim

    population = np.random.uniform(bounds[0][0], bounds[0][1], size=(pop_size, dim))
    best_fitness = float('inf')

    for _ in range(n_generations):
        fitness = np.array([objective_func(ind) for ind in population])
        current_best = np.min(fitness)
        if current_best < best_fitness:
            best_fitness = current_best

        # 选择（锦标赛选择）
        selected_idx = []
        for _ in range(pop_size):
            tournament_size = max(2, int(pop_size * 0.1))
            contestants = np.random.choice(pop_size, tournament_size, replace=False)
            winner = contestants[np.argmin(fitness[contestants])]
            selected_idx.append(winner)

        # 交叉
        children = []
        for i in range(0, pop_size, 2):
            if i + 1 < pop_size and np.random.random() < crossover_rate:
                parent1 = population[selected_idx[i]]
                parent2 = population[selected_idx[i + 1]]
                child1 = 0.5 * (parent1 + parent2)
                child2 = 0.5 * (parent1 + parent2)
                children.extend([child1, child2])
            else:
                children.extend([
                    population[selected_idx[i]],
                    population[selected_idx[min(i + 1, pop_size - 1)]]
                ])

        # 变异
        for i in range(pop_size):
            if np.random.random() < mutation_rate:
                children[i] += np.random.normal(0, 0.1, dim)
                children[i] = np.clip(children[i], bounds[0][0], bounds[0][1])

        population = np.array(children)

    return best_fitness


def particle_swarm_optimization(params: Dict, objective_func: Callable) -> float:
    """粒子群算法实现"""
    n_particles = int(params.get('n_particles', 30))
    n_iterations = int(params.get('n_iterations', 100))
    w = params.get('inertia_weight', 0.7)
    c1 = params.get('cognitive_factor', 1.5)
    c2 = params.get('social_factor', 1.5)

    dim = 10
    bounds = [(-5.12, 5.12)] * dim

    positions = np.random.uniform(bounds[0][0], bounds[0][1], size=(n_particles, dim))
    velocities = np.zeros((n_particles, dim))

    personal_best = positions.copy()
    personal_best_scores = np.array([objective_func(p) for p in positions])
    global_best_idx = np.argmin(personal_best_scores)
    global_best = personal_best[global_best_idx].copy()
    global_best_score = personal_best_scores[global_best_idx]

    for _ in range(n_iterations):
        for i in range(n_particles):
            r1, r2 = np.random.random(2)
            velocities[i] = (
                    w * velocities[i] +
                    c1 * r1 * (personal_best[i] - positions[i]) +
                    c2 * r2 * (global_best - positions[i])
            )

            positions[i] += velocities[i]
            positions[i] = np.clip(positions[i], bounds[0][0], bounds[0][1])

            current_score = objective_func(positions[i])
            if current_score < personal_best_scores[i]:
                personal_best_scores[i] = current_score
                personal_best[i] = positions[i].copy()

                if current_score < global_best_score:
                    global_best_score = current_score
                    global_best = positions[i].copy()

    return global_best_score


def differential_evolution(params: Dict, objective_func: Callable) -> float:
    """差分进化算法实现"""
    pop_size = int(params.get('pop_size', 50))
    n_generations = int(params.get('n_generations', 100))
    F = params.get('mutation_factor', 0.8)
    CR = params.get('crossover_rate', 0.9)

    dim = 10
    bounds = [(-5.12, 5.12)] * dim

    population = np.random.uniform(bounds[0][0], bounds[0][1], size=(pop_size, dim))
    best_fitness = float('inf')

    for _ in range(n_generations):
        fitness = np.array([objective_func(ind) for ind in population])
        current_best = np.min(fitness)
        if current_best < best_fitness:
            best_fitness = current_best

        # 变异和交叉
        for i in range(pop_size):
            # 选择三个不同的个体
            indices = [idx for idx in range(pop_size) if idx != i]
            a, b, c = np.random.choice(indices, 3, replace=False)

            # 变异
            mutant = population[a] + F * (population[b] - population[c])
            mutant = np.clip(mutant, bounds[0][0], bounds[0][1])

            # 交叉
            trial = np.copy(population[i])
            crossover_points = np.random.rand(dim) < CR
            if not np.any(crossover_points):
                crossover_points[np.random.randint(dim)] = True
            trial[crossover_points] = mutant[crossover_points]

            # 选择
            trial_fitness = objective_func(trial)
            if trial_fitness < fitness[i]:
                population[i] = trial
                fitness[i] = trial_fitness

    return best_fitness


# 算法映射
ALGORITHMS = {
    "遗传算法(GA)": genetic_algorithm,
    "粒子群算法(PSO)": particle_swarm_optimization,
    "差分进化(DE)": differential_evolution
}

# 参数范围定义
PARAM_RANGES = {
    "遗传算法(GA)": {
        "pop_size": (20, 200),
        "n_generations": (50, 200),
        "crossover_rate": (0.6, 0.9),
        "mutation_rate": (0.01, 0.2)
    },
    "粒子群算法(PSO)": {
        "n_particles": (20, 100),
        "n_iterations": (50, 200),
        "inertia_weight": (0.5, 1.0),
        "cognitive_factor": (1.0, 2.0),
        "social_factor": (1.0, 2.0)
    },
    "差分进化(DE)": {
        "pop_size": (20, 100),
        "n_generations": (50, 200),
        "mutation_factor": (0.5, 1.0),
        "crossover_rate": (0.7, 0.95)
    }
}


# 超参调优策略
def bayesian_optimization_tuning(algorithm: Callable, param_ranges: Dict, objective_func: Callable,
                                 n_iter: int = 50) -> Dict:
    """贝叶斯优化调优"""

    def black_box(**params):
        return -algorithm(params, objective_func)  # 最大化负适应度

    optimizer = BayesianOptimization(
        f=black_box,
        pbounds=param_ranges,
        random_state=42,
    )

    optimizer.maximize(
        init_points=10,
        n_iter=n_iter,
    )

    return optimizer.max


# 参数重要性分析
def calculate_parameter_importance(algorithm: Callable, param_ranges: Dict, objective_func: Callable,
                                   n_samples: int = 100) -> Dict:
    """计算参数重要性"""
    # 生成参数样本
    param_names = list(param_ranges.keys())
    samples = {}
    for param, (low, high) in param_ranges.items():
        samples[param] = np.random.uniform(low, high, n_samples)

    samples_df = pd.DataFrame(samples)

    # 运行实验
    results = samples_df.copy()
    fitness_values = []
    for idx, params in samples_df.iterrows():
        fitness = algorithm(params.to_dict(), objective_func)
        fitness_values.append(fitness)

    results['fitness'] = fitness_values

    # 使用随机森林评估重要性
    X = results.drop('fitness', axis=1).values
    y = results['fitness'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    importances = rf.feature_importances_
    importance_dict = dict(zip(param_names, importances))

    return importance_dict


# 页面布局
def main():
    st.title("🧬 进化算法超参调优平台")

    # 全局状态初始化
    if 'results' not in st.session_state:
        st.session_state.results = {}

    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 参数配置")

        # 目标函数输入
        st.subheader("🎯 目标函数")
        func_input = st.text_area(
            "输入目标函数（Python表达式）",
            value="def objective(x):\n    return np.sum(x**2 - 10*np.cos(2*np.pi*x)) + 10*len(x)",
            height=120
        )

        # 算法选择
        st.subheader("🧬 算法选择")
        selected_algorithms = st.multiselect(
            "选择要分析的算法",
            list(ALGORITHMS.keys()),
            default=["遗传算法(GA)", "粒子群算法(PSO)"]
        )

        # 调优策略
        st.subheader("🔧 调优策略")
        tuning_method = st.selectbox(
            "选择超参调优方法",
            ["贝叶斯优化", "网格搜索", "随机搜索"]
        )

        # 实验参数
        st.subheader("📊 实验参数")
        n_runs = st.slider("实验运行次数", min_value=10, max_value=200, value=50)
        n_samples = st.slider("参数采样点数", min_value=50, max_value=500, value=100)

        # 操作按钮
        st.subheader("🚀 操作")
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            analyze_btn = st.button("🔍 参数重要性", use_container_width=True)
        with col_btn2:
            tune_btn = st.button("🎯 超参调优", use_container_width=True)
        with col_btn3:
            compare_btn = st.button("📈 算法对比", use_container_width=True)

    # 主内容区
    tab1, tab2, tab3 = st.tabs(["参数重要性", "超参调优", "算法对比"])

    with tab1:
        if analyze_btn:
            with st.spinner("正在分析参数重要性..."):
                # 解析目标函数
                exec(func_input, globals())
                objective_func = globals()['objective']

                # 计算所有选中算法的参数重要性
                results = {}
                for algorithm_name in selected_algorithms:
                    algorithm = ALGORITHMS[algorithm_name]
                    param_ranges = PARAM_RANGES[algorithm_name]

                    importance_dict = calculate_parameter_importance(
                        algorithm, param_ranges, objective_func, n_samples
                    )
                    results[algorithm_name] = importance_dict

                # 保存结果到会话状态
                st.session_state.results['importance'] = results

                # 可视化结果
                col1, col2 = st.columns(2)
                for i, (algorithm_name, importance_dict) in enumerate(results.items()):
                    with col1 if i % 2 == 0 else col2:
                        st.subheader(f"{algorithm_name} 参数重要性")
                        fig, ax = plt.subplots(figsize=(8, 5))
                        sns.barplot(
                            x=list(importance_dict.values()),
                            y=list(importance_dict.keys()),
                            ax=ax,
                            palette="viridis"
                        )
                        ax.set_title(f"{algorithm_name} 参数重要性分数")
                        ax.set_xlabel("重要性分数")
                        ax.set_ylabel("参数名称")
                        st.pyplot(fig)

    with tab2:
        if tune_btn:
            with st.spinner("正在进行超参调优..."):
                # 解析目标函数
                exec(func_input, globals())
                objective_func = globals()['objective']

                # 执行调优
                results = {}
                for algorithm_name in selected_algorithms:
                    algorithm = ALGORITHMS[algorithm_name]
                    param_ranges = PARAM_RANGES[algorithm_name]

                    if tuning_method == "贝叶斯优化":
                        result = bayesian_optimization_tuning(algorithm, param_ranges, objective_func, n_runs)
                    else:
                        # 简化的调优实现
                        default_params = {param: (low + high) / 2 for param, (low, high) in param_ranges.items()}
                        result = {
                            "params": default_params,
                            "score": algorithm(default_params, objective_func)
                        }

                    results[algorithm_name] = result

                # 保存结果到会话状态
                st.session_state.results['tuning'] = results

                # 显示调优结果
                for algorithm_name, result in results.items():
                    st.subheader(f"{algorithm_name} 调优结果")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**最佳参数：** ")
                        st.json(result["params"])
                    with col2:
                        st.metric("最佳适应度值", f"{result['score']:.4f}")

    with tab3:
        if compare_btn:
            with st.spinner("正在对比算法性能..."):
                # 解析目标函数
                exec(func_input, globals())
                objective_func = globals()['objective']

                # 对比算法性能
                results = []
                for algorithm_name in selected_algorithms:
                    algorithm = ALGORITHMS[algorithm_name]
                    default_params = {param: (low + high) / 2 for param, (low, high) in
                                      PARAM_RANGES[algorithm_name].items()}

                    scores = []
                    for _ in range(n_runs):
                        score = algorithm(default_params, objective_func)
                        scores.append(score)

                    results.append({
                        "algorithm": algorithm_name,
                        "average_score": np.mean(scores),
                        "std_score": np.std(scores),
                        "min_score": np.min(scores),
                        "max_score": np.max(scores)
                    })

                # 保存结果到会话状态
                st.session_state.results['comparison'] = results

                # 可视化对比
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("算法性能对比")
                    compare_df = pd.DataFrame(results)
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.barplot(
                        x="average_score",
                        y="algorithm",
                        data=compare_df,
                        ax=ax,
                        palette="coolwarm"
                    )
                    ax.set_title("算法平均适应度值对比")
                    ax.set_xlabel("平均适应度值")
                    ax.set_ylabel("算法名称")
                    st.pyplot(fig)

                with col2:
                    st.subheader("详细性能指标")
                    st.dataframe(compare_df)


if __name__ == "__main__":
    main()