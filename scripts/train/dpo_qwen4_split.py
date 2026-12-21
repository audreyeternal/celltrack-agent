"""DPO on Qwen4-35B-A3B without the two trajectories of a pair in one batch (2026-12-04). Loaded by
scripts/train/dpo_agentic_qwen4.sh through ms-swift's --custom_register_path.

ms-swift's DPO trainer runs the chosen and the rejected trajectory as one batch of two. On Qwen4 that does not fit on a
275 GB card: the weights alone take 110 GB, the sparse-attention layers of the Transformers implementation build tensors
that grow with batch x length squared, and for a batch of two the trainer keeps the logits of nearly the whole sequence
over the 248320-token vocabulary. Here each trajectory is its own forward pass (padding cut off, logits kept only where
a trained token is predicted, as the trainer itself does for a batch of one). The log-probabilities and the loss are the
same; the peak memory is that of SFT on the longer trajectory.

Only what the recipe uses is covered: one pair per device, no packing, no ld_alpha, no auxiliary router loss.
"""
import torch
import torch.nn.functional as F

from swift.rlhf_trainers.dpo_trainer import DPOTrainer

_said = [False]


def _rows(self, batch):
    """The batch of 2 x (chosen, rejected) as a list of single-row batches, padding removed, pictures split."""
    ids, att = batch['input_ids'], batch['attention_mask']
    n = ids.shape[0]
    assert n == 2, f'one pair per device expected, got a batch of {n}'
    grid = batch.get('image_grid_thw')
    per_row = []
    if grid is not None:
        merge = self.template.processor.image_processor.merge_size ** 2
        pads = (ids == self.template.image_token_id).sum(dim=1).tolist()        # picture tokens per row
        tokens = (grid.prod(dim=1) // merge).tolist()                            # picture tokens per picture
        j = 0
        for want in pads:
            j0, got = j, 0
            while got < want:
                got += tokens[j]; j += 1
            assert got == want, 'the pictures do not divide between the two trajectories'
            per_row.append((j0, j))
        assert j == len(tokens)
        patches = [0] + grid.prod(dim=1).cumsum(0).tolist()
    out = []
    for i in range(n):
        cols = att[i].bool()
        sub = {}
        for k, v in batch.items():
            if k in ('pixel_values', 'image_grid_thw'):
                continue
            if k == 'position_ids' and v.ndim == 3:                  # (3, rows, length): time, height, width
                assert v.shape[1:] == ids.shape, v.shape
                sub[k] = v[:, i:i + 1][:, :, cols]
            elif torch.is_tensor(v) and v.ndim >= 2 and v.shape[0] == n and v.shape[1] == ids.shape[1]:
                sub[k] = v[i:i + 1][:, cols]
            elif torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == n:
                sub[k] = v[i:i + 1]
            else:
                sub[k] = v
        if grid is not None and per_row[i][1] > per_row[i][0]:
            j0, j1 = per_row[i]
            sub['image_grid_thw'] = grid[j0:j1]
            sub['pixel_values'] = batch['pixel_values'][patches[j0]:patches[j1]]
        out.append(sub)
    return out


def concatenated_forward(self, model, batch, is_ref_model=False):
    assert not self.template.padding_free and self.args.ld_alpha is None and not self.aux_loss_enabled
    if not _said[0]:
        _said[0] = True
        print(f'[dpo_qwen4_split] chosen and rejected run as separate forward passes; batch keys {sorted(batch)}', flush=True)
    logps, counts, means, nll = [], [], [], None
    for i, sub in enumerate(_rows(self, batch)):
        labels = sub.pop('labels')
        sub.pop('text_position_ids', None)
        mask = (labels != -100)[0]
        # logits only at the positions that predict a trained token, and at the last position (mixin.prepare_logits_to_keep)
        sub['logits_to_keep'] = F.pad(mask[1:], (0, 1), value=True)
        kept = torch.cat((labels[:, mask], labels.new_full((1, 1), -100)), dim=1)      # their targets, already shifted
        logits = model(**sub, use_cache=False).logits
        assert logits.shape[1] == kept.shape[1], (logits.shape, kept.shape)
        per_token, mean_logits, loss_mask = self.get_per_token_logps(logits, kept, label_pad_token_id=self.label_pad_token_id)
        logps.append(per_token.sum(-1))
        counts.append(loss_mask.sum(dim=1))
        means.append(mean_logits[loss_mask].mean())
        if i == 0 and not is_ref_model:
            nll = -per_token[loss_mask].mean()
        del logits
    output = {'chosen_logps': logps[0], 'rejected_logps': logps[1],
              'mean_chosen_logits': means[0], 'mean_rejected_logits': means[1],
              'chosen_completion_token_counts': counts[0], 'rejected_completion_token_counts': counts[1]}
    if nll is not None:
        output['nll_loss'] = nll
    return output


DPOTrainer.concatenated_forward = concatenated_forward
