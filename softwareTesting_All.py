
import random
import math

random.seed(42)

# ==========================================
# SOFTWARE TESTING OPTIMIZATION
# ==========================================

# Execution time of each test case (minutes)
TIME = [10, 15, 5, 20, 8, 12, 6, 10]

# Code coverage contribution (points)
COVERAGE = [15, 20, 10, 25, 12, 18, 8, 15]

# Fault detection score
FAULT = [8, 9, 5, 10, 7, 8, 4, 9]

# Maximum available testing time
BUDGET = 40

N = len(TIME)
POP = 30
ITERATIONS = 100


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def repair(solution):
    """Remove test cases until time fits the budget."""

    solution = [1 if x >= 0.5 else 0 for x in solution]

    while sum(
        solution[i] * TIME[i] for i in range(N)
    ) > BUDGET:

        selected = [
            i for i in range(N) if solution[i] == 1
        ]

        # Remove the least valuable test case per minute
        worst = min(
            selected,
            key=lambda i: (
                COVERAGE[i] + 2 * FAULT[i]
            ) / TIME[i]
        )

        solution[worst] = 0

    return solution


def random_solution():
    solution = [
        random.randint(0, 1) for _ in range(N)
    ]
    return repair(solution)


def testing_time(solution):
    return sum(
        solution[i] * TIME[i] for i in range(N)
    )


def fitness(solution):
    """Higher fitness means a better test selection."""

    coverage = sum(
        solution[i] * COVERAGE[i] for i in range(N)
    )

    fault_detection = sum(
        solution[i] * FAULT[i] for i in range(N)
    )

    return coverage + 2 * fault_detection


def show_result(name, solution):
    selected = [
        f"T{i+1}" for i in range(N)
        if solution[i] == 1
    ]

    coverage = sum(
        solution[i] * COVERAGE[i] for i in range(N)
    )

    fault = sum(
        solution[i] * FAULT[i] for i in range(N)
    )

    print("\n", name)
    print("Selected test cases:", selected)
    print("Testing time:", testing_time(solution), "minutes")
    print("Coverage score:", coverage)
    print("Fault detection score:", fault)
    print("Fitness:", fitness(solution))


# ==========================================
# 1. GENETIC ALGORITHM (GA)
# ==========================================

def ga():
    population = [
        random_solution() for _ in range(POP)
    ]

    for _ in range(ITERATIONS):
        population.sort(key=fitness, reverse=True)

        new_population = [
            x[:] for x in population[:2]
        ]

        while len(new_population) < POP:
            p1 = random.choice(population[:15])
            p2 = random.choice(population[:15])

            point = random.randint(1, N - 1)

            child = p1[:point] + p2[point:]

            # Mutation
            for i in range(N):
                if random.random() < 0.05:
                    child[i] = 1 - child[i]

            new_population.append(repair(child))

        population = new_population

    return max(population, key=fitness)


# ==========================================
# 2. PARTICLE SWARM OPTIMIZATION (PSO)
# ==========================================

def sigmoid(x):
    return 1 / (1 + math.exp(-max(-20, min(20, x))))


def pso():
    particles = [
        [random.uniform(-2, 2) for _ in range(N)]
        for _ in range(POP)
    ]

    velocities = [[0.0] * N for _ in range(POP)]

    def decode(position):
        return repair([
            1 if sigmoid(x) > 0.5 else 0
            for x in position
        ])

    pbest = [p[:] for p in particles]

    gbest = max(
        particles,
        key=lambda p: fitness(decode(p))
    )[:]

    w, c1, c2 = 0.7, 1.5, 1.5

    for _ in range(ITERATIONS):
        for i in range(POP):
            for j in range(N):
                r1 = random.random()
                r2 = random.random()

                velocities[i][j] = (
                    w * velocities[i][j]
                    + c1 * r1 * (pbest[i][j] - particles[i][j])
                    + c2 * r2 * (gbest[j] - particles[i][j])
                )

                particles[i][j] += velocities[i][j]

            current = decode(particles[i])
            previous = decode(pbest[i])

            if fitness(current) > fitness(previous):
                pbest[i] = particles[i][:]

        gbest = max(
            pbest,
            key=lambda p: fitness(decode(p))
        )[:]

    return decode(gbest)


# ==========================================
# 3. ANT COLONY OPTIMIZATION (ACO)
# ==========================================

def aco():
    # Each test case has pheromone for selected/not selected
    pheromone = [[1.0, 1.0] for _ in range(N)]

    alpha = 1.0
    beta = 2.0
    rho = 0.3

    best = random_solution()

    for _ in range(ITERATIONS):
        ants = []

        for _ in range(POP):
            solution = [0] * N
            remaining = BUDGET

            for i in range(N):
                if TIME[i] > remaining:
                    continue

                value = COVERAGE[i] + 2 * FAULT[i]
                heuristic = value / TIME[i]

                weights = [
                    pheromone[i][0],
                    pheromone[i][1] * heuristic ** beta
                ]

                choice = random.choices(
                    [0, 1],
                    weights=[
                        weights[0] ** alpha,
                        weights[1] ** alpha
                    ],
                    k=1
                )[0]

                solution[i] = choice

                if choice == 1:
                    remaining -= TIME[i]

            ants.append(repair(solution))

        current = max(ants, key=fitness)

        if fitness(current) > fitness(best):
            best = current[:]

        # Pheromone evaporation
        for i in range(N):
            for j in range(2):
                pheromone[i][j] *= (1 - rho)

        # Deposit pheromone on best decisions
        for i in range(N):
            decision = best[i]
            pheromone[i][decision] += (
                fitness(best) / 100
            )

    return best


# ==========================================
# 4. CUCKOO SEARCH (CS)
# ==========================================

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

    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)

    return u / (abs(v) ** (1 / beta) + 1e-10)


def cuckoo_search():
    nests = [
        random_solution() for _ in range(POP)
    ]

    pa = 0.25
    best = max(nests, key=fitness)[:]

    for _ in range(ITERATIONS):
        for i in range(POP):
            new = nests[i][:]

            # Lévy flight adapted to binary solutions
            steps = levy_flight()

            for j in range(N):
                if random.random() < min(1, abs(steps) * 0.2):
                    new[j] = 1 - new[j]

            new = repair(new)

            if fitness(new) > fitness(nests[i]):
                nests[i] = new

        # Abandon some nests
        for i in range(POP):
            if random.random() < pa:
                nests[i] = random_solution()

        current = max(nests, key=fitness)

        if fitness(current) > fitness(best):
            best = current[:]

        worst = min(range(POP), key=lambda i: fitness(nests[i]))

        if fitness(best) > fitness(nests[worst]):
            nests[worst] = best[:]

    return best


# ==========================================
# 5. GREY WOLF OPTIMIZER (GWO)
# ==========================================

def gwo():
    wolves = [
        [random.uniform(0, 1) for _ in range(N)]
        for _ in range(POP)
    ]

    def decode(wolf):
        return repair([
            1 if x > 0.5 else 0 for x in wolf
        ])

    for iteration in range(ITERATIONS):
        wolves.sort(
            key=lambda x: fitness(decode(x)),
            reverse=True
        )

        alpha = wolves[0][:]
        beta = wolves[1][:]
        delta = wolves[2][:]

        a = 2 - 2 * iteration / ITERATIONS

        new_wolves = []

        for wolf in wolves:
            new = []

            for j in range(N):
                positions = []

                for leader in [alpha, beta, delta]:
                    r1 = random.random()
                    r2 = random.random()

                    A = 2 * a * r1 - a
                    C = 2 * r2

                    D = abs(C * leader[j] - wolf[j])

                    positions.append(
                        leader[j] - A * D
                    )

                value = sum(positions) / 3
                new.append(max(0, min(1, value)))

            new_wolves.append(new)

        wolves = new_wolves

    return max(
        [decode(w) for w in wolves],
        key=fitness
    )


# ==========================================
# 6. PARALLEL CELLULAR ALGORITHM (PCA)
# ==========================================

def pca():
    rows, cols = 5, 6

    grid = [
        [random_solution() for _ in range(cols)]
        for _ in range(rows)
    ]

    for _ in range(ITERATIONS):
        new_grid = [[None] * cols for _ in range(rows)]

        for r in range(rows):
            for c in range(cols):
                neighbors = [
                    grid[r][c],
                    grid[(r+1) % rows][c],
                    grid[(r-1) % rows][c],
                    grid[r][(c+1) % cols],
                    grid[r][(c-1) % cols]
                ]

                best_neighbor = max(
                    neighbors, key=fitness
                )

                current = grid[r][c]
                new = current[:]

                for j in range(N):
                    if random.random() < 0.5:
                        new[j] = best_neighbor[j]

                    if random.random() < 0.1:
                        new[j] = 1 - new[j]

                new = repair(new)

                if fitness(new) > fitness(current):
                    new_grid[r][c] = new
                else:
                    new_grid[r][c] = current[:]

        grid = new_grid

    return max(
        [x for row in grid for x in row],
        key=fitness
    )


# ==========================================
# 7. GENE EXPRESSION ALGORITHM (GEA)
# Simplified binary gene encoding
# ==========================================

def gea():
    population = [
        [random.randint(0, 1) for _ in range(N)]
        for _ in range(POP)
    ]

    for _ in range(ITERATIONS):
        population.sort(
            key=fitness,
            reverse=True
        )

        new_population = [
            x[:] for x in population[:2]
        ]

        while len(new_population) < POP:
            p1 = random.choice(population[:15])
            p2 = random.choice(population[:15])

            point = random.randint(1, N - 1)

            child = p1[:point] + p2[point:]

            for i in range(N):
                if random.random() < 0.02:
                    child[i] = 1 - child[i]

            new_population.append(repair(child))

        population = new_population

    return max(population, key=fitness)


# ==========================================
# RUN ALL SEVEN ALGORITHMS
# ==========================================

algorithms = [
    ("Genetic Algorithm", ga),
    ("Particle Swarm Optimization", pso),
    ("Ant Colony Optimization", aco),
    ("Cuckoo Search", cuckoo_search),
    ("Grey Wolf Optimizer", gwo),
    ("Parallel Cellular Algorithm", pca),
    ("Gene Expression Algorithm", gea)
]

results = []

print("SOFTWARE TESTING OPTIMIZATION")
print("=============================")
print("Available testing time:", BUDGET, "minutes")

for name, algorithm in algorithms:
    solution = algorithm()

    results.append((name, solution))

    show_result(name, solution)

best_name, best_solution = max(
    results, key=lambda item: fitness(item[1])
)

print("\n=============================")
print("BEST ALGORITHM:", best_name)
show_result("BEST TEST SELECTION", best_solution)
