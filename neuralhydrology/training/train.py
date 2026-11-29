from neuralhydrology.training.basetrainer import BaseTrainer
from neuralhydrology.training.parallelpersistenttrainer import ParallelPersistentTrainer
from neuralhydrology.utils.config import Config


def start_training(cfg: Config):
    """Start model training.

    For persistent-state runs ('persistent_state: true', 'model: persistentlstm') the config key 'training_strategy'
    selects the trainer:

    - homogeneous (default): BaseTrainer, one basin per batch, flattened into one stream (manuscript Algorithm 1).
    - parallel: ParallelPersistentTrainer, several basins per batch, one (h, c) per basin, no flattening.

    Parameters
    ----------
    cfg : Config
        The run configuration.

    """
    # MC-LSTM is a special case, where the head returns an empty string but the model is trained as regression model.
    if cfg.head.lower() in ['regression', 'gmm', 'umal', 'cmal', '']:
        if cfg.parallel_persistent:
            trainer = ParallelPersistentTrainer(cfg=cfg)
        else:
            trainer = BaseTrainer(cfg=cfg)
    else:
        raise ValueError(f"Unknown head {cfg.head}.")
    trainer.initialize_training()
    trainer.train_and_validate()
