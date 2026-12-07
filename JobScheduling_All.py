
import numpy as np
import random
import math
import time

random.seed(42)
np.random.seed(42)

# ---------------------------------
# JOB SCHEDULING PROBLEM
# ---------------------------------

jobs = [6, 3, 8, 4]
N = len(jobs)
M = 2

# Each gene represents the machine assigned to a job.
# 0 = Machine 1, 1 = Machine 2


# ---------------------------------
# FITNESS FUNCTION
# ---------------------------------

def fitness(solution):
    load = [0] * M

    for i in range(N):
        load[int(solution[i])] += jobs[i]

    return max(load)


def random_solution():
    return np.random.randint(0, M, N)


def show_result(name, solution):
    load = [0] * M

    print("\n", name)

    for machine in range(M):
        assigned = []

        for i in range(N):
            if int(solution[i]) == machine:
                assigned.append("J" + str(i + 1))
                load[machine] += jobs[i]

        print("Machine", machine + 1, ":", assigned)
        print("Completion time:", load[machine])

    print("Makespan:", fitness(solution))


# ---------------------------------
# 1. GENETIC ALGORITHM
# ---------------------------------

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
                child[i] = 1 - child[i]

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

    pbest_score = np.array([
        fitness(np.rint(p).astype(int))
        for p in particles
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
            particles[i] = np.clip(particles[i], 0, 1)

            solution = np.rint(particles[i]).astype(int)

            score = fitness(solution)

            if score < pbest_score[i]:
                pbest[i] = particles[i].copy()
                pbest_score[i] = score

        gbest = pbest[np.argmin(pbest_score)].copy()

    return np.rint(gbest).astype(int)


# ---------------------------------
# 3. ANT COLONY OPTIMIZATION
# ---------------------------------

def aco():
    ants = 20
    pheromone = np.ones((N, M))

    best = None
    best_score = float("inf")

    for _ in range(100):

        solutions = []

        for _ in range(ants):

            solution = []

            for i in range(N):

                probabilities = pheromone[i] / sum(pheromone[i])

                machine = np.random.choice(
                    M, p=probabilities
                )

                solution.append(machine)

            solution = np.array(solution)

            score = fitness(solution)

            solutions.append((solution, score))

            if score < best_score:
                best_score = score
                best = solution.copy()

        pheromone *= 0.5

        for solution, score in solutions:

            for i in range(N):
                pheromone[i][solution[i]] += 10 / score

    return best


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

        scores = [
            fitness(np.rint(x).astype(int))
            for x in nests
        ]

        best = nests[np.argmin(scores)].copy()

        for i in range(25):

            new = nests[i] + 0.1 * levy_flight() * (
                nests[i] - best
            )

            new = np.clip(new, 0, 1)

            j = random.randrange(25)

            if fitness(np.rint(new).astype(int)) < fitness(
                np.rint(nests[j]).astype(int)
            ):
                nests[j] = new

        scores = [
            fitness(np.rint(x).astype(int))
            for x in nests
        ]

        for i in np.argsort(scores)[-6:]:
            nests[i] = np.random.rand(N)

    scores = [
        fitness(np.rint(x).astype(int))
        for x in nests
    ]

    return np.rint(nests[np.argmin(scores)]).astype(int)


# ---------------------------------
# 5. GREY WOLF OPTIMIZER
# ---------------------------------

def gwo():
    wolves = np.random.rand(30, N)

    for iteration in range(100):

        scores = [
            fitness(np.rint(x).astype(int))
            for x in wolves
        ]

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

    scores = [
        fitness(np.rint(x).astype(int))
        for x in wolves
    ]

    return np.rint(wolves[np.argmin(scores)]).astype(int)


# ---------------------------------
# 6. PARALLEL CELLULAR ALGORITHM
# ---------------------------------

def parallel_cellular():
    rows, cols = 5, 6

    population = np.random.randint(
        0, 2, (rows, cols, N)
    )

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

                candidate = best.copy()

                # Random mutation
                if random.random() < 0.3:
                    k = random.randrange(N)
                    candidate[k] = 1 - candidate[k]

                if fitness(candidate) < fitness(
                    population[i, j]
                ):
                    new_population[i, j] = candidate

        population = new_population

    cells = population.reshape(-1, N)

    return min(cells, key=fitness)


# ---------------------------------
# 7. GENE EXPRESSION ALGORITHM
# ---------------------------------

def gea():
    population = np.random.randint(0, 2, (30, N))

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

            point = random.randrange(1, N)

            child[point:] = p2[point:]

            if random.random() < 0.2:
                i = random.randrange(N)
                child[i] = 1 - child[i]

            # Gene expression: binary genes
            # directly represent machine assignments
            new_population.append(child)

        population = np.array(new_population)

    return min(population, key=fitness)


# ---------------------------------
# RUN ALL ALGORITHMS
# ---------------------------------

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

    solution = algorithm()

    end = time.perf_counter()

    show_result(name, solution)

    print("Execution time:",
          round(end - start, 5), "seconds")
