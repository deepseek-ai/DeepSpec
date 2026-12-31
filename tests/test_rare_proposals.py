"""Exercise conditional acceptance without waiting for a rare random proposal."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from deepspec.eval.base_evaluator import DraftProposal, verify_draft_tokens
from deepspec.utils.sampling import logits_to_probs, sample_residual


def verify(target_mass, draft_mass, draw):
    logits = torch.tensor([[[1.0, target_mass], [1.0, 0.0]]]).log()
    draft = logits_to_probs(torch.tensor([[[1.0, draft_mass]]]).log(), 1.0)
    proposal = DraftProposal(
        draft_token_count=1,
        verify_input_ids=torch.tensor([[0, 1]]),
        draft_probs=draft,
    )
    with patch.object(
        torch, "rand_like", side_effect=lambda x: torch.full_like(x, draw)
    ):
        return verify_draft_tokens(
            target_model=lambda **kwargs: SimpleNamespace(logits=logits),
            proposal=proposal,
            position_ids=torch.arange(2).unsqueeze(0),
            start=0,
            past_key_values_target=None,
            temperature=1.0,
            max_proposal_tokens=1,
        ).accepted_draft_tokens


@pytest.mark.parametrize("mass", [0.5, 1e-7, 5e-9, 1e-12, 1e-30])
def test_matching_proposal_is_always_accepted(mass):
    assert verify(mass, mass, 0.999) == 1


@pytest.mark.parametrize(
    "target,draft,draw,expected",
    [
        (2e-10, 8e-10, 0.24, 1),
        (2e-10, 8e-10, 0.26, 0),
        (2e-9, 8e-10, 0.99, 1),
        (0.0, 8e-10, 0.0, 0),
        (0.0, 0.0, 0.0, 0),
    ],
)
def test_acceptance_ratio_near_zero(target, draft, draw, expected):
    assert verify(target, draft, draw) == expected


@pytest.mark.parametrize("mass", [2.0**-18, 2.0**-27, 2.0**-30, 2.0**-32])
def test_sample_residual_preserves_positive_tail(mass):
    # Every weight is exactly representable in float32. Only token 2
    # has positive residual, no matter how small the transferred mass.
    draft = torch.tensor([[1 - 2.0**-10, 2.0**-10, 0.0]])
    target = torch.tensor([[1 - 2.0**-10, 2.0**-10 - mass, mass]])
    assert target.double().sum() == draft.double().sum() == 1
    with patch.object(torch, "multinomial", return_value=torch.tensor([[2]])) as draw:
        sample_residual(target, draft)
    torch.testing.assert_close(draw.call_args.args[0], torch.tensor([[0.0, 0.0, 1.0]]))


def test_sample_residual_zero_and_positive_rows():
    draft = torch.tensor([[0.25, 0.75], [0.25, 0.75]])
    target = torch.tensor([[0.25, 0.75], [0.75, 0.25]])
    with patch.object(torch, "multinomial", return_value=torch.tensor([[0], [0]])) as draw:
        sample_residual(target, draft)
    torch.testing.assert_close(draw.call_args.args[0], torch.tensor([[0.25, 0.75], [1.0, 0.0]]))
