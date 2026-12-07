
import numpy as np
import random
import math
import time

random.seed(42)
np.random.seed(42)

# ---------------------------------------
# TRAFFIC MANAGEMENT PROBLEM
# ---------------------------------------

directions = ["North", "South", "East", "West"]

vehicles = np.array([35, 25, 45, 20])

N = 4
CYCLE = 120
MIN_GREEN = 10
MAX_EXTRA = 80
SERVICE_RATE = 1.2

# Convert chromosome into green signal timings
def decode(x):
    x = np.maximum(x, 0.001)
    return MIN_GREEN + MAX_EXTRA * x / np.sum(x)


# Fitness function: lower waiting cost is better
def fitness(x):
    green = decode(x)

    waiting = np.sum(
        vehicles * (CYCLE - green) / 2
    )

    capacity = SERVICE_RATE * green

    unserved = np.maximum(vehicles - capacity, 0)

    penalty = 25 * np.sum(unserved ** 2)

    return waiting + penalty


def show_result(name, x):
    green = decode(x)

    print("\n", name)
    print("Green signal timings:")

    for i in range(N):
        print(directions[i], ":", round(green[i], 2), "seconds")

    print("Total cycle:", round(np.sum(green), 2))
    print("Waiting cost:", round(fitness(x), 2))


def random_solution():
    return np.random.rand(N)


# ---------------------------------------
# 1. GENETIC ALGORITHM (GA)
# ---------------------------------------

def ga():
    population = [random_solution() for _ in range(30)]

    for _ in range(100):

        population.sort(key=fitness)

        new_population = [
            population[0].copy(),
            population[1].copy()
        ]

        while len(new_population) < 30:

            p1, p2 = random.sample(population[:15], 2)

            point = random.randint(1, N - 1)

            child = np.concatenate((
                p1[:point],
                p2[point:]
            ))

            if random.random() < 0.2:
                i = random.randrange(N)
                child[i] = random.random()

            new_population.append(child)

        population = new_population

    return min(population, key=fitness)


# ---------------------------------------
# 2. PARTICLE SWARM OPTIMIZATION (PSO)
# ---------------------------------------

def pso():
    particles = np.random.rand(30, N)
    velocity = np.zeros((30, N))

    pbest = particles.copy()

    pbest_score = np.array([
        fitness(p) for p in particles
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

            particles[i] = np.clip(
                particles[i], 0.001, 1
            )

            score = fitness(particles[i])

            if score < pbest_score[i]:
                pbest[i] = particles[i].copy()
                pbest_score[i] = score

        gbest = pbest[np.argmin(pbest_score)].copy()

    return gbest


# ---------------------------------------
# 3. ANT COLONY OPTIMIZATION (ACO)
# ---------------------------------------

def aco():
    ants = 20
    alpha = 1
    beta = 2
    rho = 0.5
    Q = 100

    pheromone = np.ones(N)

    heuristic = vehicles / np.sum(vehicles)

    best = None
    best_score = float("inf")

    for _ in range(100):

        solutions = []

        for _ in range(ants):

            allocation = np.zeros(N)
            allocation[:] = MIN_GREEN

            # 80 seconds remain
            # Allocate in 5-second units
            for step in range(16):

                probabilities = (
                    pheromone ** alpha
                    * heuristic ** beta
                )

                probabilities /= probabilities.sum()

                chosen = np.random.choice(
                    N, p=probabilities
                )

                allocation[chosen] += 5

            # Convert green timings to normalized genes
            solution = allocation - MIN_GREEN

            score = fitness(solution)

            solutions.append((solution, score))

            if score < best_score:
                best_score = score
                best = solution.copy()

        # Pheromone evaporation
        pheromone *= (1 - rho)

        # Pheromone update
        for solution, score in solutions:

            allocation = solution

            for i in range(N):
                pheromone[i] += (
                    Q * allocation[i] / score
                )

    return best


# ---------------------------------------
# 4. CUCKOO SEARCH (CS)
# ---------------------------------------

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

    return u / (
        np.abs(v) ** (1 / beta) + 1e-10
    )


def cuckoo_search():
    nests = np.random.rand(25, N)

    best = nests[0].copy()

    for _ in range(100):

        scores = [fitness(x) for x in nests]

        best = nests[np.argmin(scores)].copy()

        for i in range(25):

            new = nests[i] + 0.01 * levy_flight() * (
                nests[i] - best
            )

            new = np.clip(new, 0.001, 1)

            j = random.randrange(25)

            if fitness(new) < fitness(nests[j]):
                nests[j] = new

        # Abandon worst nests
        scores = [fitness(x) for x in nests]

        for i in np.argsort(scores)[-6:]:
            nests[i] = random_solution()

    scores = [fitness(x) for x in nests]

    return nests[np.argmin(scores)]


# ---------------------------------------
# 5. GREY WOLF OPTIMIZER (GWO)
# ---------------------------------------

def gwo():
    wolves = np.random.rand(30, N)

    for iteration in range(100):

        scores = [fitness(x) for x in wolves]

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

                X = leader - A * D

                positions.append(X)

            wolves[i] = np.mean(positions, axis=0)

            wolves[i] = np.clip(
                wolves[i], 0.001, 1
            )

    scores = [fitness(x) for x in wolves]

    return wolves[np.argmin(scores)]


# ---------------------------------------
# 6. PARALLEL CELLULAR ALGORITHM
# ---------------------------------------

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

                candidates = [
                    population[i, j]
                ] + neighbors

                best = min(candidates, key=fitness)

                candidate = (
                    population[i, j]
                    + random.random() * (
                        best - population[i, j]
                    )
                    + np.random.normal(0, 0.05, N)
                )

                candidate = np.clip(
                    candidate, 0.001, 1
                )

                if fitness(candidate) < fitness(
                    population[i, j]
                ):
                    new_population[i, j] = candidate

        population = new_population

    cells = population.reshape(-1, N)

    return min(cells, key=fitness)


# ---------------------------------------
# 7. GENE EXPRESSION ALGORITHM (GEA)
# ---------------------------------------

def gea():
    population = np.random.rand(30, N)

    for _ in range(100):

        scores = [fitness(x) for x in population]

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

            # Crossover
            point = random.randrange(1, N)

            child[point:] = p2[point:]

            # Mutation
            if random.random() < 0.2:
                i = random.randrange(N)
                child[i] = random.random()

            # Gene expression happens during fitness evaluation
            # through the decode() function
            new_population.append(child)

        population = np.array(new_population)

    return min(population, key=fitness)


# ---------------------------------------
# RUN ALL SEVEN ALGORITHMS
# ---------------------------------------

algorithms = [
    ("Genetic Algorithm", ga),
    ("Particle Swarm Optimization", pso),
    ("Ant Colony Optimization", aco),
    ("Cuckoo Search", cuckoo_search),
    ("Grey Wolf Optimizer", gwo),
    ("Parallel Cellular Algorithm", parallel_cellular),
    ("Gene Expression Algorithm", gea)
]

for name, algorithm in algorithms:

    start = time.perf_counter()

    best = algorithm()

    end = time.perf_counter()

    show_result(name, best)

    print("Execution time:", round(end - start, 5), "seconds")
