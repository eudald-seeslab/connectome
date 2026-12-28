"""Random connectomes that depend on distances, again, with the coordinates in nanometres."""
import sys
from types import SimpleNamespace
from connectome.randomizers.generator import generate_random_connectome
generate_random_connectome(SimpleNamespace(randomization_strategy=sys.argv[1], random_seed=1714, new_connectome=True, refined_synaptic_data=False))
