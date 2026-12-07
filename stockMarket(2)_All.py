
import numpy as np
import random
import math
import matplotlib.pyplot as plt

np.random.seed(42)
random.seed(42)

# ==================================================
# 1. STOCK MARKET DATA
# ==================================================

stocks = ["Stock A", "Stock B", "Stock C", "Stock D", "Stock E"]

returns = np.array([0.12, 0.15, 0.10, 0.18, 0.14])
volatility = np.array([0.20, 0.25, 0.18, 0.30, 0.22])

correlation = np.full((5, 5), 0.25)
np.fill_diagonal(correlation, 1.0)

covariance = np.outer(volatility, volatility) * correlation

investment = 100000
risk_aversion = 3.0
iterations = 100


# ==================================================
# 2. COMMON FUNCTIONS
# ==================================================

def normalize(weights):
    weights = np.maximum(weights, 0)

    if np.sum(weights) == 0:
        return np.ones(5) / 5

    return weights / np.sum(weights)


def fitness(weights):
    weights = normalize(weights)

    expected_return = np.dot(weights, returns)
    risk = weights @ covariance @ weights

    return expected_return - risk_aversion * risk


def random_solution():
    return np.random.dirichlet(np.ones(5))


def update_history(best, history):
    if history:
        best = max(best, history[-1])

    history.append(best)
    return best


# ==================================================
# 3. GENETIC ALGORITHM
# ==================================================

def genetic_algorithm():

    population = [random_solution() for _ in range(40)]
    history = []
    best_solution = max(population, key=fitness).copy()
    best_score = fitness(best_solution)

    for generation in range(iterations):

        scores = np.array([fitness(x) for x in population])

        new_population = [
            population[i].copy()
            for i in np.argsort(scores)[-2:]
        ]

        while len(new_population) < 40:

            def select():
                indices = np.random.choice(40, 3, replace=False)
                best = max(indices, key=lambda i: scores[i])
                return population[best].copy()

            parent1 = select()
            parent2 = select()

            alpha = random.random()
            child = alpha * parent1 + (1 - alpha) * parent2

            if random.random() < 0.3:
                child += np.random.normal(0, 0.08, 5)

            new_population.append(normalize(child))

        population = new_population

        current = max(population, key=fitness)

        if fitness(current) > best_score:
            best_solution = current.copy()
            best_score = fitness(current)

        best_score = update_history(best_score, history)

    return best_solution, history


# ==================================================
# 4. PARTICLE SWARM OPTIMIZATION
# ==================================================

def particle_swarm():

    n = 35

    positions = [random_solution() for _ in range(n)]
    velocities = [np.random.uniform(-0.05, 0.05, 5) for _ in range(n)]

    pbest = [x.copy() for x in positions]
    gbest = max(pbest, key=fitness).copy()

    history = []
    best_score = fitness(gbest)

    for iteration in range(iterations):

        for i in range(n):

            r1 = np.random.random(5)
            r2 = np.random.random(5)

            velocities[i] = (
                0.7 * velocities[i]
                + 1.5 * r1 * (pbest[i] - positions[i])
                + 1.5 * r2 * (gbest - positions[i])
            )

            positions[i] = normalize(
                positions[i] + velocities[i]
            )

            if fitness(positions[i]) > fitness(pbest[i]):
                pbest[i] = positions[i].copy()

        current = max(pbest, key=fitness)

        if fitness(current) > best_score:
            gbest = current.copy()
            best_score = fitness(current)

        best_score = update_history(best_score, history)

    return gbest, history


# ==================================================
# 5. ANT COLONY OPTIMIZATION
# ==================================================

def ant_colony():

    n_ants = 30
    units = 20

    pheromone = np.ones(5)
    evaporation = 0.3

    heuristic = returns / (volatility + 0.001)

    best_solution = random_solution()
    best_score = fitness(best_solution)

    history = []

    for iteration in range(iterations):

        solutions = []

        for ant in range(n_ants):

            allocation = np.zeros(5)

            for step in range(units):

                probability = pheromone * heuristic
                probability = probability / np.sum(probability)

                selected = np.random.choice(5, p=probability)
                allocation[selected] += 1

            weights = allocation / units
            solutions.append(weights)

        current = max(solutions, key=fitness)

        if fitness(current) > best_score:
            best_solution = current.copy()
            best_score = fitness(current)

        pheromone = (
            (1 - evaporation) * pheromone
            + max(best_score, 0.001) * best_solution
        )

        pheromone = np.maximum(pheromone, 0.001)

        best_score = update_history(best_score, history)

    return best_solution, history


# ==================================================
# 6. CUCKOO SEARCH
# ==================================================

def cuckoo_search():

    nests = [random_solution() for _ in range(25)]

    beta = 1.5

    sigma = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (
            math.gamma((1 + beta) / 2)
            * beta * 2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    best_solution = max(nests, key=fitness).copy()
    best_score = fitness(best_solution)

    history = []

    for iteration in range(iterations):

        for i in range(len(nests)):

            u = np.random.normal(0, sigma, 5)
            v = np.random.normal(0, 1, 5)

            levy = u / (np.abs(v) ** (1 / beta) + 1e-10)

            candidate = normalize(nests[i] + 0.01 * levy)

            j = random.randrange(len(nests))

            if fitness(candidate) > fitness(nests[j]):
                nests[j] = candidate

        # Abandon some nests
        for i in range(len(nests)):
            if random.random() < 0.25:
                nests[i] = random_solution()

        current = max(nests, key=fitness)

        if fitness(current) > best_score:
            best_solution = current.copy()
            best_score = fitness(current)

        best_score = update_history(best_score, history)

    return best_solution, history


# ==================================================
# 7. GREY WOLF OPTIMIZER
# ==================================================

def grey_wolf():

    wolves = [random_solution() for _ in range(30)]

    best_solution = max(wolves, key=fitness).copy()
    best_score = fitness(best_solution)

    history = []

    for iteration in range(iterations):

        wolves.sort(key=fitness, reverse=True)

        alpha = wolves[0].copy()
        beta = wolves[1].copy()
        delta = wolves[2].copy()

        a = 2 - 2 * iteration / iterations

        new_wolves = []

        for wolf in wolves:

            r1, r2 = np.random.random(5), np.random.random(5)
            A1 = 2 * a * r1 - a
            C1 = 2 * r2
            D1 = np.abs(C1 * alpha - wolf)
            X1 = alpha - A1 * D1

            r1, r2 = np.random.random(5), np.random.random(5)
            A2 = 2 * a * r1 - a
            C2 = 2 * r2
            D2 = np.abs(C2 * beta - wolf)
            X2 = beta - A2 * D2

            r1, r2 = np.random.random(5), np.random.random(5)
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            D3 = np.abs(C3 * delta - wolf)
            X3 = delta - A3 * D3

            new_wolf = normalize((X1 + X2 + X3) / 3)
            new_wolves.append(new_wolf)

        wolves = new_wolves

        current = max(wolves, key=fitness)

        if fitness(current) > best_score:
            best_solution = current.copy()
            best_score = fitness(current)

        best_score = update_history(best_score, history)

    return best_solution, history


# ==================================================
# 8. PARALLEL CELLULAR ALGORITHM
# ==================================================

def parallel_cellular():

    rows = 5
    cols = 5

    population = [
        random_solution() for _ in range(rows * cols)
    ]

    best_solution = max(population, key=fitness).copy()
    best_score = fitness(best_solution)

    history = []

    for iteration in range(iterations):

        new_population = []

        for i in range(rows):
            for j in range(cols):

                index = i * cols + j

                neighbors = [
                    index,
                    ((i - 1) % rows) * cols + j,
                    ((i + 1) % rows) * cols + j,
                    i * cols + (j - 1) % cols,
                    i * cols + (j + 1) % cols
                ]

                best = max(
                    neighbors,
                    key=lambda k: fitness(population[k])
                )

                candidate = population[best].copy()
                candidate += np.random.normal(0, 0.03, 5)

                new_population.append(normalize(candidate))

        population = new_population

        current = max(population, key=fitness)

        if fitness(current) > best_score:
            best_solution = current.copy()
            best_score = fitness(current)

        best_score = update_history(best_score, history)

    return best_solution, history


# ==================================================
# 9. SIMPLIFIED GEP-INSPIRED ALGORITHM
# ==================================================

def gep_algorithm():

    bits_per_stock = 6
    chromosome_length = 5 * bits_per_stock

    population = [
        np.random.randint(0, 2, chromosome_length)
        for _ in range(40)
    ]

    def decode(chromosome):

        values = []

        for i in range(5):

            start = i * bits_per_stock
            end = start + bits_per_stock

            binary = "".join(map(str, chromosome[start:end]))

            values.append(int(binary, 2))

        return normalize(np.array(values, dtype=float))

    best_solution = decode(population[0])
    best_score = fitness(best_solution)

    history = []

    for generation in range(iterations):

        scores = [
            fitness(decode(chromosome))
            for chromosome in population
        ]

        new_population = []

        best_index = np.argmax(scores)

        new_population.append(
            population[best_index].copy()
        )

        while len(new_population) < 40:

            p1, p2 = random.sample(population, 2)

            point = random.randint(1, chromosome_length - 1)

            child = np.concatenate([
                p1[:point],
                p2[point:]
            ])

            for i in range(chromosome_length):
                if random.random() < 0.02:
                    child[i] = 1 - child[i]

            new_population.append(child)

        population = new_population

        current = max(
            population,
            key=lambda x: fitness(decode(x))
        )

        current_solution = decode(current)

        if fitness(current_solution) > best_score:
            best_solution = current_solution.copy()
            best_score = fitness(current_solution)

        best_score = update_history(best_score, history)

    return best_solution, history


# ==================================================
# 10. RUN ALL SEVEN ALGORITHMS
# ==================================================

results = [
    ("Genetic Algorithm", *genetic_algorithm()),
    ("Particle Swarm Optimization", *particle_swarm()),
    ("Ant Colony Optimization", *ant_colony()),
    ("Cuckoo Search", *cuckoo_search()),
    ("Grey Wolf Optimizer", *grey_wolf()),
    ("Parallel Cellular Algorithm", *parallel_cellular()),
    ("GEP-inspired Algorithm", *gep_algorithm())
]


# ==================================================
# 11. DISPLAY INDIVIDUAL ALGORITHM RESULTS
# ==================================================

print("\n========== STOCK MARKET OPTIMIZATION RESULTS ==========")

for name, weights, history in results:

    weights = normalize(weights)

    expected_return = np.dot(weights, returns)
    risk = np.sqrt(weights @ covariance @ weights)

    print("\n", name)
    print("-" * 50)

    for i in range(5):

        amount = weights[i] * investment

        print(
            stocks[i],
            ":",
            round(weights[i] * 100, 2),
            "% | Investment: Rs.",
            round(amount, 2)
        )

    print("Expected Annual Return:", round(expected_return * 100, 2), "%")
    print("Annual Risk:", round(risk * 100, 2), "%")
    print("Best Fitness Score:", round(fitness(weights), 5))


# ==================================================
# 12. FINAL COMPARISON TABLE
# ==================================================

print("\n\n========== FINAL COMPARISON ==========")
print("-" * 80)

print(
    f"{'Algorithm':<32}"
    f"{'Return (%)':<15}"
    f"{'Risk (%)':<12}"
    f"{'Fitness':<12}"
)

for name, weights, history in results:

    weights = normalize(weights)

    ret = np.dot(weights, returns) * 100
    risk = np.sqrt(weights @ covariance @ weights) * 100
    score = fitness(weights)

    print(
        f"{name:<32}"
        f"{ret:<15.2f}"
        f"{risk:<12.2f}"
        f"{score:<12.5f}"
    )

best_result = max(results, key=lambda x: fitness(x[1]))

print("\nBest Algorithm:", best_result[0])
print("Best Fitness:", round(fitness(best_result[1]), 5))


# ==================================================
# 13. PLOT SEVEN SEPARATE LINE GRAPHS
# ==================================================

for name, weights, history in results:

    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, iterations + 1),
        history,
        linewidth=2,
        marker=".",
        markersize=4
    )

    plt.title(name + " - Fitness Convergence")
    plt.xlabel("Number of Iterations")
    plt.ylabel("Best Fitness Score")

    plt.grid(True)
    plt.tight_layout()
    plt.show()
