import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from deepspec.eval.base_evaluator import DraftProposal, generate_decoding_sample


class TestDecodingBudget(unittest.TestCase):
    def _generate(self, budget, *, reject=False, stop=None, block=4):
        prompt = torch.tensor([[1, 2]])
        target_positions = []
        observed = []

        def target(*, input_ids, position_ids, **kwargs):
            target_positions.extend(position_ids[0].tolist())
            logits = F.one_hot((input_ids + 1) % 16, 16).float()
            count = kwargs.get("logits_to_keep", input_ids.shape[1])
            return SimpleNamespace(logits=logits[:, -count:])

        def propose(*, output_ids, start, **kwargs):
            current = output_ids[:, start : start + 1]
            count = kwargs.get("max_draft_tokens", block)
            token_ids = (current + torch.arange(count + 1)) % 16
            if reject:
                token_ids[:, 1:] = 0
            return DraftProposal(count, token_ids, F.one_hot(token_ids[:, 1:], 16).float())

        result = generate_decoding_sample(
            target_model=target,
            input_ids=prompt,
            max_new_tokens=budget,
            max_proposal_tokens=block,
            temperature=0,
            stop_token_ids=stop,
            init_context=lambda **kwargs: None,
            propose=propose,
            update=lambda *args: None,
            post_verify=lambda p, v: observed.append(v.effective_proposal_length),
        )
        # The prompt ends in 2, and the target always predicts its input plus one.
        expected = list(range(3, 3 + budget))
        if stop:
            for i, token in enumerate(expected):
                if token in stop:
                    expected = expected[:i + 1]
                    break
        self.assertEqual(result.output_ids[0].tolist(), [1, 2] + expected)
        self.assertEqual(sum(result.acceptance_lengths), max(0, len(expected) - 1))
        self.assertEqual(observed, result.proposal_lengths)
        self.assertEqual(result.accepted_draft_lengths, [
            0 if reject else length for length in result.proposal_lengths
        ])
        self.assertEqual(result.verify_count, len(observed))
        self.assertTrue(all(p < prompt.shape[1] + budget for p in target_positions))
        return result

    def test_prefill_consumes_one_token(self):
        for budget in (0, 1):
            with self.subTest(budget=budget):
                self.assertEqual(self._generate(budget).verify_count, 0)
        self.assertEqual(self._generate(0, stop=[3]).num_output_tokens, 0)

    def test_partial_and_exact_blocks(self):
        for budget in (2, 4, 5, 6, 7, 12):
            with self.subTest(budget=budget):
                self._generate(budget)

    def test_rejection_and_eos(self):
        self._generate(7, reject=True)
        self._generate(7, stop=[3])
        self._generate(7, stop=[5])
        self._generate(4, stop=[7])


if __name__ == "__main__":
    unittest.main()
