
import numpy as np
import matplotlib.pyplot as plt
import math

np.random.seed(42)

# --------------------------------------------------
# 1. GENERATE SIMULATED IMAGE DETECTION DATA
# --------------------------------------------------

FEATURES = [
    "Package",
    "Shipping Label",
    "Barcode",
    "Damage Check",
    "Packaging"
]

def generate_data(samples):
    X = np.random.uniform(0, 1, (samples, 5))

    # Higher values indicate better detection,
    # except damage, where a higher value means more damage.
    score = (
        0.18 * X[:, 0] +
        0.22 * X[:, 1] +
        0.22 * X[:, 2] +
        0.18 * (1 - X[:, 3]) +
        0.20 * X[:, 4]
    )

    y = (score >= 0.68).astype(int)

    # Add a small amount of classification noise
    noise = np.random.rand(samples) < 0.04
    y[noise] = 1 - y[noise]

    return X, y


X_train, y_train = generate_data(500)
X_test, y_test = generate_data(200)


# --------------------------------------------------
# 2. COMMON FITNESS FUNCTION
# --------------------------------------------------

DIM = 6
POPULATION = 30
ITERATIONS = 80


def decode(solution):
    weights = np.maximum(solution[:5], 0.001)
    weights = weights / np.sum(weights)

    threshold = 0.35 + 0.50 * solution[5]

    return weights, threshold


def predict(X, solution):
    weights, threshold = decode(solution)

    # Convert damage into a positive quality score
    adjusted = X.copy()
    adjusted[:, 3] = 1 - adjusted[:, 3]

    scores = adjusted @ weights

    return (scores >= threshold).astype(int)


def fitness(solution):
    predictions = predict(X_train, solution)
    accuracy = np.mean(predictions == y_train)

    return accuracy


def update_best(candidate, best, best_score, history):
    score = fitness(candidate)

    if score > best_score:
        best = candidate.copy()
        best_score = score

    history.append(best_score)

    return best, best_score


# --------------------------------------------------
# 3. GENETIC ALGORITHM (GA)
# --------------------------------------------------

def genetic_algorithm():

    population = np.random.rand(POPULATION, DIM)

    best = population[0].copy()
    best_score = fitness(best)
    history = [best_score]

    for _ in range(ITERATIONS):

        scores = np.array([fitness(p) for p in population])

        order = np.argsort(scores)[::-1]

        new_population = [
            population[order[0]].copy(),
            population[order[1]].copy()
        ]

        while len(new_population) < POPULATION:

            p1 = population[np.random.choice(order[:15])]
            p2 = population[np.random.choice(order[:15])]

            alpha = np.random.rand()

            child = alpha * p1 + (1 - alpha) * p2

            if np.random.rand() < 0.8:
                child += np.random.normal(0, 0.12, DIM)

            child = np.clip(child, 0, 1)

            new_population.append(child)

        population = np.array(new_population)

        best, best_score = update_best(
            population[np.argmax(
                [fitness(p) for p in population]
            )],
            best, best_score, history
        )

    return best, history


# --------------------------------------------------
# 4. PARTICLE SWARM OPTIMIZATION (PSO)
# --------------------------------------------------

def particle_swarm():

    position = np.random.rand(POPULATION, DIM)
    velocity = np.random.uniform(-0.1, 0.1,
                                 (POPULATION, DIM))

    personal_best = position.copy()

    personal_scores = np.array([
        fitness(p) for p in position
    ])

    index = np.argmax(personal_scores)

    global_best = personal_best[index].copy()
    global_score = personal_scores[index]

    history = [global_score]

    for _ in range(ITERATIONS):

        for i in range(POPULATION):

            r1 = np.random.rand(DIM)
            r2 = np.random.rand(DIM)

            velocity[i] = (
                0.7 * velocity[i]
                + 1.5 * r1 * (personal_best[i] - position[i])
                + 1.5 * r2 * (global_best - position[i])
            )

            position[i] += velocity[i]
            position[i] = np.clip(position[i], 0, 1)

            score = fitness(position[i])

            if score > personal_scores[i]:
                personal_best[i] = position[i].copy()
                personal_scores[i] = score

            if score > global_score:
                global_best = position[i].copy()
                global_score = score

        history.append(global_score)

    return global_best, history


# --------------------------------------------------
# 5. ANT COLONY OPTIMIZATION (ACO)
# --------------------------------------------------

def ant_colony():

    levels = np.linspace(0, 1, 11)

    pheromone = np.ones((DIM, len(levels)))

    best = np.random.rand(DIM)
    best_score = fitness(best)

    history = [best_score]

    for _ in range(ITERATIONS):

        candidates = []
        candidate_indices = []
        scores = []

        for ant in range(POPULATION):

            indices = []

            for d in range(DIM):

                probabilities = pheromone[d] / np.sum(
                    pheromone[d]
                )

                selected = np.random.choice(
                    len(levels), p=probabilities
                )

                indices.append(selected)

            candidate = levels[indices]

            score = fitness(candidate)

            candidates.append(candidate)
            candidate_indices.append(indices)
            scores.append(score)

            if score > best_score:
                best = candidate.copy()
                best_score = score

        pheromone *= 0.85

        elite = np.argsort(scores)[-5:]

        for i in elite:

            deposit = max(scores[i], 0.01)

            for d, selected in enumerate(candidate_indices[i]):
                pheromone[d, selected] += deposit

        history.append(best_score)

    return best, history


# --------------------------------------------------
# 6. CUCKOO SEARCH (CS)
# --------------------------------------------------

def cuckoo_search():

    nests = np.random.rand(POPULATION, DIM)

    best = nests[0].copy()
    best_score = fitness(best)

    history = [best_score]

    for _ in range(ITERATIONS):

        for i in range(POPULATION):

            beta = 1.5

            sigma = (
                math.gamma(1 + beta)
                * np.sin(np.pi * beta / 2)
                / (
                    math.gamma((1 + beta) / 2)
                    * beta
                    * 2 ** ((beta - 1) / 2)
                )
            ) ** (1 / beta)

            u = np.random.normal(0, sigma, DIM)
            v = np.random.normal(0, 1, DIM)

            step = u / (np.abs(v) ** (1 / beta) + 1e-10)

            new_solution = (
                nests[i]
                + 0.01 * step * (nests[i] - best)
            )

            new_solution = np.clip(new_solution, 0, 1)

            if fitness(new_solution) > fitness(nests[i]):
                nests[i] = new_solution

        # Abandon some nests and generate new ones
        for i in range(POPULATION):

            if np.random.rand() < 0.25:
                nests[i] = np.random.rand(DIM)

        scores = np.array([fitness(n) for n in nests])

        index = np.argmax(scores)

        if scores[index] > best_score:
            best = nests[index].copy()
            best_score = scores[index]

        history.append(best_score)

    return best, history


# --------------------------------------------------
# 7. GREY WOLF OPTIMIZER (GWO)
# --------------------------------------------------

def grey_wolf():

    wolves = np.random.rand(POPULATION, DIM)

    best = wolves[0].copy()
    best_score = fitness(best)

    history = [best_score]

    for iteration in range(ITERATIONS):

        scores = np.array([fitness(w) for w in wolves])

        order = np.argsort(scores)[::-1]

        alpha = wolves[order[0]].copy()
        beta = wolves[order[1]].copy()
        delta = wolves[order[2]].copy()

        a = 2 - 2 * iteration / ITERATIONS

        for i in range(POPULATION):

            r1 = np.random.rand(DIM)
            r2 = np.random.rand(DIM)

            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D1 = np.abs(C1 * alpha - wolves[i])
            X1 = alpha - A1 * D1

            r1 = np.random.rand(DIM)
            r2 = np.random.rand(DIM)

            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D2 = np.abs(C2 * beta - wolves[i])
            X2 = beta - A2 * D2

            r1 = np.random.rand(DIM)
            r2 = np.random.rand(DIM)

            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D3 = np.abs(C3 * delta - wolves[i])
            X3 = delta - A3 * D3

            wolves[i] = np.clip(
                (X1 + X2 + X3) / 3, 0, 1
            )

        scores = np.array([fitness(w) for w in wolves])

        index = np.argmax(scores)

        if scores[index] > best_score:
            best = wolves[index].copy()
            best_score = scores[index]

        history.append(best_score)

    return best, history


# --------------------------------------------------
# 8. PARALLEL CELLULAR ALGORITHM (PCA)
# --------------------------------------------------

def parallel_cellular():

    cells = np.random.rand(POPULATION, DIM)

    best = cells[0].copy()
    best_score = fitness(best)

    history = [best_score]

    for _ in range(ITERATIONS):

        scores = np.array([fitness(c) for c in cells])

        new_cells = cells.copy()

        for i in range(POPULATION):

            left = (i - 1) % POPULATION
            right = (i + 1) % POPULATION

            neighborhood = [left, i, right]

            local_best = neighborhood[
                np.argmax(scores[neighborhood])
            ]

            candidate = (
                cells[i]
                + 0.45 * (cells[local_best] - cells[i])
                + np.random.normal(0, 0.08, DIM)
            )

            candidate = np.clip(candidate, 0, 1)

            if fitness(candidate) > scores[i]:
                new_cells[i] = candidate

        cells = new_cells

        scores = np.array([fitness(c) for c in cells])

        index = np.argmax(scores)

        if scores[index] > best_score:
            best = cells[index].copy()
            best_score = scores[index]

        history.append(best_score)

    return best, history


# --------------------------------------------------
# 9. GENE EXPRESSION PROGRAMMING (GEP-INSPIRED)
# --------------------------------------------------

GENE_BITS = 8
CHROMOSOME_LENGTH = DIM * GENE_BITS


def decode_gene(chromosome):

    solution = []

    for i in range(DIM):

        start = i * GENE_BITS
        end = start + GENE_BITS

        bits = chromosome[start:end]

        value = int("".join(map(str, bits)), 2)

        solution.append(value / 255)

    return np.array(solution)


def gene_expression():

    population = np.random.randint(
        0, 2, (POPULATION, CHROMOSOME_LENGTH)
    )

    best = decode_gene(population[0])
    best_score = fitness(best)

    history = [best_score]

    for _ in range(ITERATIONS):

        scores = np.array([
            fitness(decode_gene(c))
            for c in population
        ])

        order = np.argsort(scores)[::-1]

        new_population = [
            population[order[0]].copy(),
            population[order[1]].copy()
        ]

        while len(new_population) < POPULATION:

            p1 = population[np.random.choice(order[:15])]
            p2 = population[np.random.choice(order[:15])]

            point = np.random.randint(1, CHROMOSOME_LENGTH)

            child = np.concatenate([
                p1[:point],
                p2[point:]
            ])

            mutation = np.random.rand(CHROMOSOME_LENGTH) < 0.01
            child[mutation] = 1 - child[mutation]

            new_population.append(child)

        population = np.array(new_population)

        scores = np.array([
            fitness(decode_gene(c))
            for c in population
        ])

        index = np.argmax(scores)

        candidate = decode_gene(population[index])

        if scores[index] > best_score:
            best = candidate.copy()
            best_score = scores[index]

        history.append(best_score)

    return best, history


# --------------------------------------------------
# 10. RUN ALL SEVEN ALGORITHMS
# --------------------------------------------------

algorithms = {
    "Genetic Algorithm": genetic_algorithm,
    "Particle Swarm Optimization": particle_swarm,
    "Ant Colony Optimization": ant_colony,
    "Cuckoo Search": cuckoo_search,
    "Grey Wolf Optimizer": grey_wolf,
    "Parallel Cellular Algorithm": parallel_cellular,
    "Gene Expression Programming": gene_expression
}

results = {}

print("\nIMAGE DISPATCH DETECTION")
print("=" * 65)

for name, algorithm in algorithms.items():

    best_solution, history = algorithm()

    weights, threshold = decode(best_solution)

    train_accuracy = fitness(best_solution)

    test_predictions = predict(X_test, best_solution)
    test_accuracy = np.mean(test_predictions == y_test)

    results[name] = {
        "solution": best_solution,
        "history": history,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy
    }

    print("\nAlgorithm:", name)
    print("Best feature weights:")

    for feature, weight in zip(FEATURES, weights):
        print(f"{feature}: {weight:.3f}")

    print("Detection threshold:", round(threshold, 3))
    print("Training accuracy:", round(train_accuracy * 100, 2), "%")
    print("Testing accuracy:", round(test_accuracy * 100, 2), "%")


# --------------------------------------------------
# 11. TEST PACKAGE DISPATCH DECISIONS
# --------------------------------------------------

best_algorithm = max(
    results,
    key=lambda name: results[name]["test_accuracy"]
)

best_solution = results[best_algorithm]["solution"]

print("\n" + "=" * 65)
print("PACKAGE DISPATCH PREDICTIONS")
print("Best algorithm:", best_algorithm)
print("=" * 65)

predictions = predict(X_test[:10], best_solution)

for i, prediction in enumerate(predictions):

    status = "READY TO DISPATCH" if prediction == 1 else "NOT READY"

    print(f"Package {i + 1}: {status}")


# --------------------------------------------------
# 12. ALGORITHM COMPARISON
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL ALGORITHM COMPARISON")
print("=" * 65)

print(f"{'Algorithm':35s} {'Train %':>10s} {'Test %':>10s}")

for name, result in results.items():

    print(
        f"{name:35s}"
        f"{result['train_accuracy'] * 100:10.2f}"
        f"{result['test_accuracy'] * 100:10.2f}"
    )

print("\nBest algorithm:", best_algorithm)


# --------------------------------------------------
# 13. SEVEN SEPARATE CONVERGENCE GRAPHS
# --------------------------------------------------

for name, result in results.items():

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(len(result["history"])),
        np.array(result["history"]) * 100,
        linewidth=2
    )

    plt.title(name + " - Image Dispatch Detection")
    plt.xlabel("Iterations")
    plt.ylabel("Best Training Accuracy (%)")
    plt.grid(True)

    plt.tight_layout()

    plt.show()
