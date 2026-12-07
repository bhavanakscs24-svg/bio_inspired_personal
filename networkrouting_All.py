
import random
import numpy as np
import math

# ---------------------------------
# NETWORK DEFINITION
# ---------------------------------

nodes = ["A", "B", "C", "D", "E", "F"]
N = len(nodes)

edges = [
    ("A", "B", 4),
    ("A", "C", 2),
    ("B", "C", 1),
    ("B", "D", 5),
    ("C", "D", 8),
    ("C", "E", 10),
    ("D", "E", 2),
    ("D", "F", 6),
    ("E", "F", 3),
    ("B", "E", 7)
]

# Adjacency matrix
cost = np.full((N, N), np.inf)

for i in range(N):
    cost[i][i] = 0

for u, v, w in edges:
    i, j = nodes.index(u), nodes.index(v)
    cost[i][j] = w
    cost[j][i] = w

SOURCE = 0
DEST = 5

# ---------------------------------
# FITNESS FUNCTION
# ---------------------------------

def fitness(path):
    if path[0] != SOURCE or path[-1] != DEST:
        return float("inf")

    if len(set(path)) != len(path):
        return float("inf")

    total = 0

    for i in range(len(path) - 1):
        c = cost[path[i]][path[i + 1]]

        if not np.isfinite(c):
            return float("inf")

        total += c

    return total


def random_path():
    middle = random.sample([1, 2, 3, 4], 4)
    return [SOURCE] + middle + [DEST]


def decode(keys):
    middle = np.argsort(keys[1:5]) + 1
    return [SOURCE] + list(middle) + [DEST]


def random_keys():
    return np.random.rand(N)


def show_result(name, path):
    route = " -> ".join(nodes[i] for i in path)

    print("\n", name)
    print("Route:", route)
    print("Total Cost:", fitness(path))


# ---------------------------------
# 1. GENETIC ALGORITHM
# ---------------------------------

def ga_crossover(p1, p2):
    a, b = sorted(random.sample(range(1, 5), 2))

    child = [-1] * N
    child[0] = SOURCE
    child[5] = DEST

    child[a:b+1] = p1[a:b+1]

    remaining = [x for x in p2[1:5] if x not in child]

    k = 0

    for i in range(1, 5):
        if child[i] == -1:
            child[i] = remaining[k]
            k += 1

    return child


def ga_mutate(path):
    a, b = random.sample(range(1, 5), 2)
    path[a], path[b] = path[b], path[a]
    return path


def genetic_algorithm():
    population = [random_path() for _ in range(40)]

    for _ in range(100):
        population.sort(key=fitness)

        new_population = population[:2]

        while len(new_population) < 40:
            p1, p2 = random.sample(population[:20], 2)

            child = ga_crossover(p1, p2)

            if random.random() < 0.2:
                child = ga_mutate(child)

            new_population.append(child)

        population = new_population

    return min(population, key=fitness)


# ---------------------------------
# 2. PARTICLE SWARM OPTIMIZATION
# ---------------------------------

def pso():
    particles = np.random.rand(30, N)
    velocity = np.zeros((30, N))

    pbest = particles.copy()

    scores = np.array([
        fitness(decode(p)) for p in particles
    ])

    pbest_score = scores.copy()
    gbest = particles[np.argmin(scores)].copy()

    for _ in range(100):
        for i in range(30):

            r1 = np.random.rand(N)
            r2 = np.random.rand(N)

            velocity[i] = (
                0.7 * velocity[i]
                + 1.5 * r1 * (pbest[i] - particles[i])
                + 1.5 * r2 * (gbest - particles[i])
            )

            particles[i] += velocity[i]
            particles[i] = np.clip(particles[i], 0, 1)

            score = fitness(decode(particles[i]))

            if score < pbest_score[i]:
                pbest[i] = particles[i].copy()
                pbest_score[i] = score

        gbest = pbest[np.argmin(pbest_score)].copy()

    return decode(gbest)


# ---------------------------------
# 3. ANT COLONY OPTIMIZATION
# ---------------------------------

def aco():
    ants = 20
    alpha = 1
    beta = 2
    rho = 0.5
    Q = 100

    pheromone = np.ones((N, N))

    heuristic = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            if cost[i][j] > 0 and np.isfinite(cost[i][j]):
                heuristic[i][j] = 1 / cost[i][j]

    best_path = None
    best_cost = float("inf")

    for _ in range(100):
        routes = []

        for _ in range(ants):
            path = [SOURCE]
            visited = {SOURCE}

            while path[-1] != DEST:

                current = path[-1]

                choices = [
                    j for j in range(N)
                    if j not in visited
                    and np.isfinite(cost[current][j])
                ]

                if not choices:
                    break

                probabilities = np.array([
                    pheromone[current][j] ** alpha
                    * heuristic[current][j] ** beta
                    for j in choices
                ])

                probabilities /= probabilities.sum()

                next_node = np.random.choice(
                    choices, p=probabilities
                )

                path.append(next_node)
                visited.add(next_node)

            if path[-1] == DEST:
                routes.append(path)

                d = fitness(path)

                if d < best_cost:
                    best_cost = d
                    best_path = path.copy()

        pheromone *= (1 - rho)

        for path in routes:
            d = fitness(path)

            for i in range(len(path) - 1):
                a, b = path[i], path[i + 1]
                pheromone[a][b] += Q / d
                pheromone[b][a] += Q / d

    return best_path


# ---------------------------------
# 4. CUCKOO SEARCH
# ---------------------------------

def levy_flight():
    beta = 1.5

    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (
            math.gamma((1 + beta) / 2)
            * beta * 2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma, N)
    v = np.random.normal(0, 1, N)

    return u / (np.abs(v) ** (1 / beta) + 1e-10)


def cuckoo_search():
    nests = np.random.rand(25, N)

    for _ in range(100):
        scores = [fitness(decode(x)) for x in nests]

        best = nests[np.argmin(scores)].copy()

        for i in range(25):
            new = nests[i] + 0.01 * levy_flight() * (
                nests[i] - best
            )

            new = np.clip(new, 0, 1)

            j = random.randrange(25)

            if fitness(decode(new)) < fitness(decode(nests[j])):
                nests[j] = new

        scores = [fitness(decode(x)) for x in nests]

        for i in np.argsort(scores)[-6:]:
            nests[i] = np.random.rand(N)

    scores = [fitness(decode(x)) for x in nests]

    return decode(nests[np.argmin(scores)])


# ---------------------------------
# 5. GREY WOLF OPTIMIZER
# ---------------------------------

def gwo():
    wolves = np.random.rand(30, N)

    for iteration in range(100):

        scores = [fitness(decode(x)) for x in wolves]

        order = np.argsort(scores)

        alpha = wolves[order[0]].copy()
        beta = wolves[order[1]].copy()
        delta = wolves[order[2]].copy()

        a = 2 - 2 * iteration / 100

        for i in range(30):
            positions = []

            for leader in [alpha, beta, delta]:

                r1 = np.random.rand(N)
                r2 = np.random.rand(N)

                A = 2 * a * r1 - a
                C = 2 * r2

                D = np.abs(C * leader - wolves[i])

                positions.append(leader - A * D)

            wolves[i] = np.mean(positions, axis=0)
            wolves[i] = np.clip(wolves[i], 0, 1)

    scores = [fitness(decode(x)) for x in wolves]

    return decode(wolves[np.argmin(scores)])


# ---------------------------------
# 6. PARALLEL CELLULAR ALGORITHM
# ---------------------------------

def parallel_cellular():
    rows, cols = 5, 6

    population = np.random.rand(rows, cols, N)

    for _ in range(100):
        new_population = population.copy()

        for i in range(rows):
            for j in range(cols):

                neighbors = [
                    population[(i-1) % rows, j],
                    population[(i+1) % rows, j],
                    population[i, (j-1) % cols],
                    population[i, (j+1) % cols]
                ]

                candidates = [population[i, j]] + neighbors

                best = min(
                    candidates,
                    key=lambda x: fitness(decode(x))
                )

                candidate = (
                    population[i, j]
                    + random.random() * (
                        best - population[i, j]
                    )
                    + np.random.normal(0, 0.05, N)
                )

                candidate = np.clip(candidate, 0, 1)

                if fitness(decode(candidate)) < fitness(
                    decode(population[i, j])
                ):
                    new_population[i, j] = candidate

        population = new_population

    cells = population.reshape(-1, N)

    scores = [fitness(decode(x)) for x in cells]

    return decode(cells[np.argmin(scores)])


# ---------------------------------
# 7. GENE EXPRESSION ALGORITHM
# ---------------------------------

def gea():
    population = np.random.rand(30, N)

    for _ in range(100):

        scores = [fitness(decode(x)) for x in population]

        order = np.argsort(scores)

        new_population = [
            population[order[0]].copy(),
            population[order[1]].copy()
        ]

        while len(new_population) < 30:

            p1, p2 = random.sample(
                list(population[order[:15]]), 2
            )

            child = p1.copy()

            point = random.randrange(1, N)

            child[point:] = p2[point:]

            if random.random() < 0.2:
                index = random.randrange(1, 5)
                child[index] = random.random()

            new_population.append(child)

        population = np.array(new_population)

    scores = [fitness(decode(x)) for x in population]

    return decode(population[np.argmin(scores)])


# ---------------------------------
# RUN ALL ALGORITHMS
# ---------------------------------

algorithms = [
    ("Genetic Algorithm", genetic_algorithm),
    ("Particle Swarm Optimization", pso),
    ("Ant Colony Optimization", aco),
    ("Cuckoo Search", cuckoo_search),
    ("Grey Wolf Optimizer", gwo),
    ("Parallel Cellular Algorithm", parallel_cellular),
    ("Gene Expression Algorithm", gea)
]

for name, algorithm in algorithms:

    route = algorithm()

    if route is None:
        print("\n", name, ": No valid route found")
    else:
        show_result(name, route)
