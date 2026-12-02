# SPDX-License-Identifier: MIT
"""V4.1's checkpoint check at launch, and its Engram tables as the files have
them.

Weights go through `atom.model_loader.loader.load_model` like every other
model's, the Engram tables too (`model_ops.engram.device.layer.EngramEmbed`).
"""

from atom.models.deepseek_v41.weights import CheckpointReader, checkpoint_schema


def check_checkpoint(directory, config) -> None:
    """Raise unless the checkpoint holds exactly the tensors the config's
    schema names, each with its shape and dtype (`CheckpointReader`)."""
    with CheckpointReader(directory, checkpoint_schema(config)):
        pass


def file_tables(directory, config) -> dict:
    """The Engram tables as the checkpoint's files hold them, mapped, by
    layer id: the host gather's whole tables where the load left a row range
    (a weight cache daemon's)."""
    with CheckpointReader(directory, checkpoint_schema(config)) as reader:
        return reader.engram_tables(config)
