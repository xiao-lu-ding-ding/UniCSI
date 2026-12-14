"""Run the core model on a small synthetic heterogeneous batch."""

import torch

from unicsi_core import UniCSICore, CoreConfig


def synthetic_batch() -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    batch_size, max_links, max_subcarriers, max_time = 2, 5, 12, 24
    amplitude = torch.randn(
        batch_size, max_links, max_subcarriers, max_time
    ).abs()
    link_valid = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )
    device_ids = torch.tensor([[0, 0, 1, 1, 2], [0, 0, 1, -1, -1]])
    subcarrier_valid = torch.zeros(
        batch_size, max_subcarriers, dtype=torch.bool
    )
    subcarrier_valid[0, :12] = True
    subcarrier_valid[1, :9] = True
    time_valid = torch.zeros(
        batch_size, max_links, max_time, dtype=torch.bool
    )
    lengths = [[24, 21, 23, 20, 22], [18, 20, 17, 0, 0]]
    for sample_index, sample_lengths in enumerate(lengths):
        for link_index, length in enumerate(sample_lengths):
            time_valid[sample_index, link_index, :length] = True
    frequency = torch.arange(max_subcarriers).float().expand(batch_size, -1)
    return {
        "amplitude": amplitude,
        "link_valid": link_valid,
        "device_ids": device_ids,
        "subcarrier_valid": subcarrier_valid,
        "time_valid": time_valid,
        "frequency": frequency,
    }


def main() -> None:
    config = CoreConfig(
        patch_size=4,
        retained_subcarriers=3,
        frequency_embed_dim=4,
        model_dim=32,
        num_heads=4,
        num_layers=2,
        feedforward_dim=64,
        dropout=0.0,
        calibration_rank=4,
        descriptor_dim=8,
        num_seeds=3,
        classifier_num_heads=4,
        post_dim=8,
        classifier_hidden_dim=32,
        num_classes=4,
    )
    model = UniCSICore(config)
    batch = synthetic_batch()

    model.train()
    generator = torch.Generator().manual_seed(11)
    loss = model.pretraining_loss(**batch, generator=generator)

    model.eval()
    with torch.no_grad():
        logits = model.classify(**batch)
    print(f"masked reconstruction loss: {loss.item():.6f}")
    print(f"classification logits: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
