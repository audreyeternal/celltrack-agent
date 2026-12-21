"""scripts/train/dpo_qwen4_split.py for pairs whose rejected side is a sample cut at a runaway turn (2026-12-11,
agentic_pairs.py --cut-rejected). Loaded through --custom_register_path in place of that file.

Such a rejected trajectory ends with reasoning that the token limit cut. The template closes it with
</think><|im_end|>, two tokens the model never wrote. Left in the loss, DPO would lower their probability after a long
run of reasoning, which is the opposite of what the pair is for (it should make the long run less likely, not make the
model less willing to end it). Here they are taken out of the rejected side's loss. They are recognised by their
place: the last two trained tokens are </think> directly followed by <|im_end|>. A turn that ends in a call or in
text never looks like that. Everything else is dpo_qwen4_split.py.
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

from swift.rlhf_trainers.dpo_trainer import DPOTrainer

_here = Path(__file__).resolve().parent if '__file__' in globals() else Path('scripts/train')
_spec = importlib.util.spec_from_file_location('dpo_qwen4_split_base', _here / 'dpo_qwen4_split.py')
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
_rows = _base._rows
_state = {'said': False, 'ids': None, 'cut': 0, 'seen': 0}


def mask_cut(labels, think_close, im_end):
    """labels (1, length) of a rejected trajectory with the template's closing of a cut turn set to -100; whether it was one."""
    pos = (labels[0] != -100).nonzero().flatten()
    if len(pos) >= 2 and pos[-1] == pos[-2] + 1 and labels[0, pos[-1]] == im_end and labels[0, pos[-2]] == think_close:
        labels = labels.clone()
        labels[0, pos[-2:]] = -100
        return labels, True
    return labels, False


def concatenated_forward(self, model, batch, is_ref_model=False):
    assert not self.template.padding_free and self.args.ld_alpha is None and not self.aux_loss_enabled
    if _state['ids'] is None:
        tok = self.template.tokenizer
        _state['ids'] = (tok.tokenize_segment('</think>', allow_special=True)[0], tok.tokenize_segment('<|im_end|>', allow_special=True)[0])
        print(f'[dpo_qwen4_split_cut] chosen and rejected run as separate forward passes; the closing of a cut turn '
              f'(tokens {_state["ids"]}) is not in the rejected loss; batch keys {sorted(batch)}', flush=True)
    logps, counts, means, nll = [], [], [], None
    for i, sub in enumerate(_rows(self, batch)):
        labels = sub.pop('labels')
        if i == 1:
            labels, was_cut = mask_cut(labels, *_state['ids'])
            if not is_ref_model:
                _state['seen'] += 1
                _state['cut'] += int(was_cut)
                if was_cut and _state['cut'] in (1, 10, 100):
                    print(f'[dpo_qwen4_split_cut] rejected sides cut at a runaway turn so far: {_state["cut"]} of {_state["seen"]}', flush=True)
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
