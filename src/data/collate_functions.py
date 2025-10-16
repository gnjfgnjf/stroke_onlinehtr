import torch
import numpy as np


def ctc_loss_collator(batch: list[dict]) -> dict:
    """Collator to prepare batches that are compatible with CTC loss."""

    batch_size = len(batch)

    labels = [sample['label'] for sample in batch]
    inks = [sample['ink'] for sample in batch]

    label_lengths = [len(label) for label in labels]
    max_label_length = max(label_lengths)

    ink_lengths = [ink.shape[0] for ink in inks]
    max_ink_length = max(ink_lengths)

    channel_dimensions = [ink.shape[1] for ink in inks]
    # ensure all samples share same channel dimension
    assert all(cd == channel_dimensions[0] for cd in channel_dimensions), "Inconsistent channel dimensions in batch"
    channel_dimension = int(channel_dimensions[0])

    # promote dtype safely to float32 for model input
    ink_type = torch.float32

    # Batched input
    X_tensor_batched = torch.zeros((max_ink_length, batch_size, channel_dimension), dtype=ink_type)
    for i_batch in range(batch_size):
        X_tensor_batched[:ink_lengths[i_batch], i_batch, :] = inks[i_batch].to(ink_type)

    # Batched label
    y_tensor_batched = torch.full((batch_size, max_label_length), fill_value=0, dtype=torch.int64)
    for i_batch in range(batch_size):
        y_tensor_batched[i_batch, :label_lengths[i_batch]] = labels[i_batch]

    # return {
    #     'ink': X_tensor_batched,
    #     'label': y_tensor_batched,
    #     'ink_lengths': ink_lengths,
    #     'label_lengths': label_lengths,
    #     'label_str': [sample['label_str'] for sample in batch],
    #     'sample_name': [sample['sample_name'] for sample in batch], 
    # }

    return {
        'ink': X_tensor_batched,                   # (T, B, C)
        'label': y_tensor_batched,                 # (B, S)
        'ink_lengths': torch.tensor(ink_lengths, dtype=torch.int32),
        'label_lengths': torch.tensor(label_lengths, dtype=torch.int32),
        'label_str': [sample['label_str'] for sample in batch],
        'sample_name': [sample['sample_name'] for sample in batch],
    }