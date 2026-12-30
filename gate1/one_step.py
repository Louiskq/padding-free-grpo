"""One offline GRPO training step, small enough to read. Runs on a laptop CPU in a few seconds, without Halo.

    python gate1/one_step.py
    python gate1/one_step.py --scores 1.0 0.5 0.0
    python gate1/one_step.py --answers "4 <end>" "it is 5 <end>" "no <end>"

The maths follows the benchmark's settings in Halo: advantages from the rank of each score (`quantile_norm`), a loss of
-(probability x advantage) for each token (`prob_weighted`), averaged over the real tokens (`dapo`).
Left out: Halo's floor on the log-probabilities of below-average answers (`min_log_prob`), which this script never needs
to explain the step, and the optimizer, which is plain gradient descent here.
"""

import argparse
from statistics import NormalDist

import torch
from torch import nn

WORDS = "<pad> <end> what is 2 + ? it 3 4 5 i do not know the answer maybe no yes".split()
PAD = WORDS.index("<pad>")
QUESTION = "what is 2 + 2 ?"
ANSWERS = ["4 <end>", "it is 5 <end>", "i do not know the answer <end>"]
SCORES = [1.0, 0.0, 0.5]


class TinyModel(nn.Module):
    """Reads tokens left to right and gives a score to every word in WORDS as the next one."""

    def __init__(self, width: int = 32, longest: int = 64):
        super().__init__()
        self.word = nn.Embedding(len(WORDS), width)
        self.position = nn.Embedding(longest, width)
        self.layer = nn.TransformerEncoderLayer(width, 4, 64, dropout=0.0, batch_first=True, norm_first=True)
        self.output = nn.Linear(width, len(WORDS))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.size(1)
        # Each token may look only at itself and at earlier tokens. Padding is on the right, so no real token sees it.
        hide_future = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        return self.output(self.layer(self.word(ids) + self.position(torch.arange(length)), src_mask=hide_future))


def encode(text: str) -> list[int]:
    if unknown := [word for word in text.split() if word not in WORDS]:
        raise SystemExit(f"{unknown} not in the vocabulary. Use: {' '.join(WORDS[1:])}")
    return [WORDS.index(word) for word in text.split()]


def advantages_from(scores: list[float]) -> torch.Tensor:
    """Halo's `quantile_norm`: rank the scores (equal scores share a rank), then map the ranks onto a bell curve."""
    ranks = [sum(s < score for s in scores) + (sum(s == score for s in scores) + 1) / 2 for score in scores]
    return torch.tensor([NormalDist().inv_cdf((rank - 0.5) / len(scores)) for rank in ranks])


def answer_logps(model: nn.Module, question: list[int], padded: torch.Tensor) -> torch.Tensor:
    """The log-probability the model gives to each answer token, padding included."""
    rows = torch.cat([torch.tensor(question).expand(len(padded), -1), padded], dim=1)
    # The output at one position predicts the NEXT token, so the last question token predicts the first answer token.
    logits = model(rows)[:, len(question) - 1 : -1]
    return logits.log_softmax(-1).gather(-1, padded.unsqueeze(-1)).squeeze(-1)


def title(text: str) -> None:
    print(f"\n=== {text} ===")


def show(padded: torch.Tensor, mask: torch.Tensor, values: torch.Tensor) -> None:
    for i, row in enumerate(padded):
        cells = [f"{WORDS[t]}:{v:+.3f}" if m else "--" for t, m, v in zip(row, mask[i], values[i], strict=True)]
        print(f"  answer {i + 1}  " + "  ".join(f"{cell:<13}" for cell in cells))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=float, nargs="+", default=SCORES)
    parser.add_argument("--answers", nargs="+", default=ANSWERS)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    args = parser.parse_args()
    if len(args.scores) != len(args.answers):
        raise SystemExit("give one score per answer")
    torch.manual_seed(0)
    model = TinyModel()

    question, answers = encode(QUESTION), [encode(answer) for answer in args.answers]
    title("1. Tokens: each word becomes a number")
    print(f"  question  {QUESTION}  ->  {question}")
    for i, (text, ids) in enumerate(zip(args.answers, answers, strict=True), 1):
        print(f"  answer {i}  {text}  ->  {ids}")

    longest = max(map(len, answers))
    padded = torch.tensor([ids + [PAD] * (longest - len(ids)) for ids in answers])
    mask = torch.tensor([[1] * len(ids) + [0] * (longest - len(ids)) for ids in answers])
    title("2. Padding: answers filled out to the longest one")
    for i in range(len(answers)):
        print(f"  answer {i + 1}  ids {padded[i].tolist()}  mask {mask[i].tolist()}")
    real, total = int(mask.sum()), mask.numel()
    print(f"  answer grid {list(padded.shape)} = {total} cells: {real} real, {total - real} padding")

    advantages = advantages_from(args.scores)
    title("3. Advantages: was each answer better or worse than the others?")
    for i, (score, advantage) in enumerate(zip(args.scores, advantages, strict=True), 1):
        print(f"  answer {i}  score {score}  ->  advantage {advantage:+.3f}")

    logps = answer_logps(model, question, padded)
    title("4. Log-probabilities: how likely the model finds each token")
    print(f"  model input {[len(answers), len(question) + longest]} -> one log-probability per answer cell")
    show(padded, mask, logps)

    per_token = -(logps.exp() * advantages.unsqueeze(1)) * mask
    loss = per_token.sum() / mask.sum()
    title("5. Loss: -(probability x advantage) per token, averaged over the real tokens")
    show(padded, mask, per_token)
    print(f"  sum {per_token.sum():+.4f} / {real} real tokens = loss {loss:+.4f}")

    loss.backward()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter -= args.learning_rate * parameter.grad
        after = answer_logps(model, question, padded)
    title("6. One weight update: average probability of each answer's real tokens")
    for i, advantage in enumerate(advantages):
        old, new = (((x[i].exp() * mask[i]).sum() / mask[i].sum()).item() for x in (logps, after))
        print(f"  answer {i + 1}  advantage {advantage:+.3f}  {old:.4f} -> {new:.4f}  ({new - old:+.4f})")
    new_loss = -((after.exp() * advantages.unsqueeze(1)) * mask).sum() / mask.sum()
    print(f"  loss {loss:+.4f} -> {new_loss:+.4f}")


if __name__ == "__main__":
    main()
