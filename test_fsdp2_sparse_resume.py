from pathlib import Path

import torch
from accelerate import Accelerator, FullyShardedDataParallelPlugin
from torch import nn

from lerobot.distributed.checkpoint import load_sharded_optimizer, save_sharded_optimizer


class SparseGradModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.used = nn.Linear(4, 4)
        self.unused = nn.Linear(4, 4)

    def forward(self, inputs):
        return self.used(inputs).sum()


def main():
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type="SHARDED_STATE_DICT")
    accelerator = Accelerator(fsdp_plugin=plugin)
    root = Path("/opt/data/pi05-runtime-cache/test_sparse_optimizer")

    model = SparseGradModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model, optimizer = accelerator.prepare(model, optimizer)
    accelerator.backward(model(torch.ones(2, 4, device=accelerator.device)))
    optimizer.step()
    optimizer.zero_grad()
    save_sharded_optimizer(accelerator, optimizer, model, root)

    resumed_model = SparseGradModel()
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=9e-3)
    resumed_model, resumed_optimizer = accelerator.prepare(resumed_model, resumed_optimizer)
    load_sharded_optimizer(accelerator, resumed_optimizer, resumed_model, root)

    state = resumed_optimizer.state_dict()
    assert len(state["state"]) == 2, state["state"].keys()
    assert state["param_groups"][0]["lr"] == 1e-3
    if accelerator.is_main_process:
        print("sparse optimizer resume OK", len(state["state"]), state["param_groups"][0]["lr"])


if __name__ == "__main__":
    main()
