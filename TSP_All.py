
import numpy as np
import random
import math

# --------------------------------
# COMMON TSP PROBLEM
# --------------------------------

cities = np.array([
    [0, 0],    # A
    [2, 6],    # B
    [5, 3],    # C
    [6, 7],    # D
    [8, 2]     # E
])

N = len(cities)

# Distance matrix
dist = np.zeros((N, N))

for i in range(N):
    for j in range(N):
        dist[i][j] = np.linalg.norm(cities[i] - cities[j])


# Calculate total route distance
def fitness(route):
    total = 0
    for i in range(N):
        total += dist[route[i]][route[(i + 1) % N]]
    return total


def decode(keys):
    return np.argsort(keys)


def random_keys():
    return np.random.rand(N)


def random_route():
    return random.sample(range(N), N)


def show_result(name, route):
    names = ["A", "B", "C", "D", "E"]
    path = [names[i] for i in route]
    path.append(path[0])

    print("\n", name)
    print("Route:", " -> ".join(path))
    print("Distance:", round(fitness(route), 2))


# --------------------------------
# 1. GENETIC ALGORITHM (GA)
# --------------------------------

def crossover(p1, p2):
    a, b = sorted(random.sample(range(N), 2))

    child = [-1] * N
    child[a:b] = p1[a:b]

    remaining = [x for x in p2 if x not in child]

    k = 0
    for i in range(N):
        if child[i] == -1:
            child[i] = remaining[k]
            k += 1

    return child


def mutate(route):
    a, b = random.sample(range(N), 2)
    route[a], route[b] = route[b], route[a]
    return route


def genetic_algorithm():
    population = [random_route() for _ in range(30)]

    for _ in range(100):
        population.sort(key=fitness)

        new_population = population[:2]

        while len(new_population) < 30:
            p1, p2 = random.sample(population[:15], 2)

            child = crossover(p1, p2)

            if random.random() < 0.2:
                child = mutate(child)

            new_population.append(child)

        population = new_population

    return min(population, key=fitness)


# --------------------------------
# 2. PARTICLE SWARM OPTIMIZATION
# --------------------------------

def pso():
    particles = np.random.rand(30, N)
    velocity = np.zeros((30, N))

    pbest = particles.copy()
    pbest_score = np.array([
        fitness(decode(p)) for p in particles
    ])

    gbest = pbest[np.argmin(pbest_score)].copy()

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

            score = fitness(decode(particles[i]))

            if score < pbest_score[i]:
                pbest[i] = particles[i].copy()
                pbest_score[i] = score

        gbest = pbest[np.argmin(pbest_score)].copy()

    return decode(gbest)


# --------------------------------
# 3. ANT COLONY OPTIMIZATION
# --------------------------------

def aco():
    ants = 20
    alpha = 1
    beta = 2
    rho = 0.5
    Q = 100

    pheromone = np.ones((N, N))
    heuristic = 1 / (dist + 1e-10)
    np.fill_diagonal(heuristic, 0)

    best_route = None
    best_distance = float("inf")

    for _ in range(100):
        routes = []

        for _ in range(ants):
            route = [0]

            while len(route) < N:
                current = route[-1]

                choices = [
                    city for city in range(N)
                    if city not in route
                ]

                probabilities = np.array([
                    (pheromone[current][city] ** alpha)
                    * (heuristic[current][city] ** beta)
                    for city in choices
                ])

                probabilities /= probabilities.sum()

                next_city = np.random.choice(
                    choices, p=probabilities
                )

                route.append(next_city)

            routes.append(route)

            d = fitness(route)

            if d < best_distance:
                best_distance = d
                best_route = route.copy()

        # Evaporation
        pheromone *= (1 - rho)

        # Deposit pheromone
        for route in routes:
            d = fitness(route)

            for i in range(N):
                a = route[i]
                b = route[(i + 1) % N]
                pheromone[a][b] += Q / d
                pheromone[b][a] += Q / d

    return best_route


# --------------------------------
# 4. CUCKOO SEARCH (CS)
# --------------------------------

def levy_flight():
    beta = 1.5

    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (
            math.gamma((1 + beta) / 2)
            * beta
            * 2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma, N)
    v = np.random.normal(0, 1, N)

    return u / (np.abs(v) ** (1 / beta) + 1e-10)


def cuckoo_search():
    nests = np.random.rand(25, N)

    best = nests[0].copy()

    for _ in range(100):

        scores = np.array([
            fitness(decode(nest)) for nest in nests
        ])

        best = nests[np.argmin(scores)].copy()

        for i in range(25):
            step = levy_flight()

            new_nest = nests[i] + 0.01 * step * (
                nests[i] - best
            )

            new_nest = np.clip(new_nest, 0, 1)

            j = random.randrange(25)

            if fitness(decode(new_nest)) < fitness(decode(nests[j])):
                nests[j] = new_nest

        # Abandon worst nests
        count = int(0.25 * 25)

        scores = np.array([
            fitness(decode(nest)) for nest in nests
        ])

        worst = np.argsort(scores)[-count:]

        for i in worst:
            nests[i] = np.random.rand(N)

    scores = [fitness(decode(n)) for n in nests]

    return decode(nests[np.argmin(scores)])


# --------------------------------
# 5. GREY WOLF OPTIMIZER (GWO)
# --------------------------------

def gwo():
    wolves = np.random.rand(30, N)

    for iteration in range(100):

        scores = np.array([
            fitness(decode(w)) for w in wolves
        ])

        order = np.argsort(scores)

        alpha = wolves[order[0]].copy()
        beta = wolves[order[1]].copy()
        delta = wolves[order[2]].copy()

        a = 2 - 2 * iteration / 100

        for i in range(30):
            new_positions = []

            for leader in [alpha, beta, delta]:

                r1 = np.random.rand(N)
                r2 = np.random.rand(N)

                A = 2 * a * r1 - a
                C = 2 * r2

                D = np.abs(C * leader - wolves[i])

                X = leader - A * D

                new_positions.append(X)

            wolves[i] = np.mean(new_positions, axis=0)
            wolves[i] = np.clip(wolves[i], 0, 1)

    scores = [fitness(decode(w)) for w in wolves]

    return decode(wolves[np.argmin(scores)])


# --------------------------------
# 6. PARALLEL CELLULAR ALGORITHM
# --------------------------------

def parallel_cellular():
    rows, cols = 5, 6
    population = np.random.rand(rows, cols, N)

    for _ in range(100):

        new_population = population.copy()

        for i in range(rows):
            for j in range(cols):

                neighbors = [
                    population[(i - 1) % rows, j],
                    population[(i + 1) % rows, j],
                    population[i, (j - 1) % cols],
                    population[i, (j + 1) % cols]
                ]

                candidates = [population[i, j]] + neighbors

                local_best = min(
                    candidates,
                    key=lambda x: fitness(decode(x))
                )

                # Update using the local best neighbor
                candidate = (
                    population[i, j]
                    + random.random() * (
                        local_best - population[i, j]
                    )
                    + np.random.normal(0, 0.05, N)
                )

                candidate = np.clip(candidate, 0, 1)

                if fitness(decode(candidate)) < fitness(
                    decode(population[i, j])
                ):
                    new_population[i, j] = candidate

        population = new_population

    all_cells = population.reshape(-1, N)

    scores = [fitness(decode(x)) for x in all_cells]

    return decode(all_cells[np.argmin(scores)])


# --------------------------------
# 7. GENE EXPRESSION ALGORITHM
# --------------------------------

def gene_expression():
    population = np.random.rand(30, N)

    for _ in range(100):

        scores = np.array([
            fitness(decode(genes)) for genes in population
        ])

        order = np.argsort(scores)

        # Keep the best two chromosomes
        new_population = [
            population[order[0]].copy(),
            population[order[1]].copy()
        ]

        while len(new_population) < 30:

            # Select parents
            p1, p2 = random.sample(
                list(population[order[:15]]), 2
            )

            child = p1.copy()

            # Crossover
            point = random.randrange(1, N)

            child[point:] = p2[point:]

            # Mutation
            if random.random() < 0.2:
                index = random.randrange(N)
                child[index] = random.random()

            # Gene expression: convert genes into city order
            new_population.append(child)

        population = np.array(new_population)

    scores = [
        fitness(decode(genes)) for genes in population
    ]

    return decode(population[np.argmin(scores)])


# --------------------------------
# RUN ALL SEVEN ALGORITHMS
# --------------------------------

algorithms = [
    ("Genetic Algorithm", genetic_algorithm),
    ("Particle Swarm Optimization", pso),
    ("Ant Colony Optimization", aco),
    ("Cuckoo Search", cuckoo_search),
    ("Grey Wolf Optimizer", gwo),
    ("Parallel Cellular Algorithm", parallel_cellular),
    ("Gene Expression Algorithm", gene_expression)
]

for name, algorithm in algorithms:
    best_route = algorithm()
    show_result(name, best_route)
