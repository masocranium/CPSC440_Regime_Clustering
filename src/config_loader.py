"""Load model hyperparameters from YAML configs in the configs/ folder."""
import os
import yaml


CONFIGS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'configs')
)


def load_config(name):
    """Load a config YAML by name (with or without .yaml extension).

    Example:
        cfg = load_config('hmm')
        n_states = cfg['hmm']['n_states_range']
    """
    if not name.endswith('.yaml'):
        name = name + '.yaml'
    path = os.path.join(CONFIGS_DIR, name)
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_all_configs():
    """Return dict of all configs keyed by base filename."""
    configs = {}
    for fname in os.listdir(CONFIGS_DIR):
        if fname.endswith('.yaml'):
            configs[fname[:-5]] = load_config(fname)
    return configs
