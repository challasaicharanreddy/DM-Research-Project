"""Bounded teaching–learning-based optimization for minimization."""

import numpy as np


def minimize(objective, initial, lower, upper, population_size, iterations, rng, progress=None):
    """Return the best candidate and the best training loss after each iteration."""
    if population_size < 2 or iterations < 1:
        raise ValueError("TLBO requires at least two learners and one iteration.")

    population = rng.uniform(lower, upper, size=(population_size, initial.size))
    population[0] = np.clip(initial, lower, upper)
    losses = np.array([objective(candidate) for candidate in population])
    history = [float(losses.min())]

    if progress is not None:
        progress(0, history[0])

    def accept(index, proposal):
        proposal = np.clip(proposal, lower, upper)
        loss = objective(proposal)
        if loss < losses[index]:
            population[index] = proposal
            losses[index] = loss

    for iteration in range(1, iterations + 1):
        teacher = population[losses.argmin()].copy()
        mean = population.mean(axis=0)
        for index in range(population_size):
            factor = rng.integers(1, 3)
            step = rng.random() * (teacher - factor * mean)
            accept(index, population[index] + step)

        for index in range(population_size):
            peer = rng.integers(population_size - 1)
            if peer >= index:
                peer += 1
            if losses[index] == losses[peer]:
                continue
            difference = population[index] - population[peer]
            if losses[index] > losses[peer]:
                difference = -difference
            accept(index, population[index] + rng.random() * difference)

        history.append(float(losses.min()))
        if progress is not None:
            progress(iteration, history[-1])

    return population[losses.argmin()].copy(), history
