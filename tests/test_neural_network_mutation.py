
import numpy as np
import pytest

from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.mutation import GenomeMutator


def create_genome():
    return NeuralNetworkGenome(
        input_size=2,
        hidden_size=2,
        output_size=1,
        parameters=np.zeros(9),
    )


def test_mutation_preserves_genome_architecture():
    genome = create_genome()

    mutator = GenomeMutator(seed=42)
    mutated = mutator.mutate(genome)

    assert mutated.input_size == genome.input_size
    assert mutated.hidden_size == genome.hidden_size
    assert mutated.output_size == genome.output_size


def test_zero_mutation_rate_leaves_parameters_unchanged():
    genome = create_genome()

    mutator = GenomeMutator(mutation_rate=0.0, seed=42)
    mutated = mutator.mutate(genome)

    assert np.array_equal(mutated.parameters, genome.parameters)


def test_mutation_changes_parameters_when_rate_is_one():
    genome = create_genome()

    mutator = GenomeMutator(mutation_rate=1.0, seed=42)
    mutated = mutator.mutate(genome)

    assert np.any(mutated.parameters != genome.parameters)


def test_mutation_does_not_modify_original_genome():
    genome = create_genome()
    original_parameters = genome.parameters.copy()

    mutator = GenomeMutator(seed=42)
    mutator.mutate(genome)

    assert np.array_equal(genome.parameters, original_parameters)


def test_mutation_returns_a_new_genome():
    genome = create_genome()

    mutator = GenomeMutator(seed=42)
    mutated = mutator.mutate(genome)

    assert mutated is not genome
    assert mutated.parameters is not genome.parameters


def test_mutation_is_reproducible_with_same_seed():
    genome = create_genome()

    first = GenomeMutator(seed=42).mutate(genome)
    second = GenomeMutator(seed=42).mutate(genome)

    assert np.array_equal(first.parameters, second.parameters)


def test_zero_mutation_strength_leaves_parameters_unchanged():
    genome = create_genome()

    mutator = GenomeMutator(
        mutation_rate=1.0,
        mutation_strength=0.0,
        seed=42,
    )
    mutated = mutator.mutate(genome)

    assert np.array_equal(mutated.parameters, genome.parameters)


@pytest.mark.parametrize("mutation_rate", [-0.1, 1.1])
def test_mutator_rejects_invalid_mutation_rate(mutation_rate):
    with pytest.raises(ValueError):
        GenomeMutator(mutation_rate=mutation_rate)


def test_mutator_rejects_negative_mutation_strength():
    with pytest.raises(ValueError):
        GenomeMutator(mutation_strength=-0.1)
