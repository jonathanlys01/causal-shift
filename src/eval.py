import argparse
import math
import os
from dataclasses import dataclass
from functools import partial
from typing import Union

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

from config import Config
from model import ResidualGPT
from model_gated import GatedResidualGPT


BLOCK_SIZE = 1024
EPS = 1e-8
DEFAULT_CONFIG = Config()


def _cos(x: torch.Tensor, y: torch.Tensor) -> float:
    return F.cosine_similarity(x, y, dim=-1).mean().item()


@dataclass
class TrajectoryStats:
    proj_positions: torch.Tensor
    cos_to_input: torch.Tensor
    cos_to_output: torch.Tensor
    total_tokens: int

    def normalize(self):
        if self.total_tokens > 0:
            self.proj_positions /= self.total_tokens
            self.cos_to_input /= self.total_tokens
            self.cos_to_output /= self.total_tokens


@torch.no_grad()
def gen_trajectories(
    model: Union[ResidualGPT, GatedResidualGPT],
    final_norm: torch.nn.Module,
    stats: TrajectoryStats,
    h_states: list[torch.Tensor],
):
    n_layers = model.config.n_layer

    # get input and output representations
    input_repr = h_states[0][0]  # (seq_len, n_embd)
    input_repr = final_norm(input_repr)

    output_repr = h_states[-1][0]  # (seq_len, n_embd)

    axis = output_repr - input_repr
    axis_norm = axis / axis.norm()

    for i in range(n_layers):  # include final norm
        h = h_states[i][0, :, :]  # (seq_len, n_embd)
        h_norm = final_norm(h)

        # projection position
        # scalar projection of hs - input_vec onto the unit axis
        diff = h_norm - input_repr
        proj = torch.dot(diff.flatten(), axis_norm.flatten())
        proj /= torch.dot((output_repr - input_repr).flatten(), axis_norm.flatten())
        stats.proj_positions[i] += proj.item()

        # cosine similarities
        cos_inp = _cos(h_norm, h_states[0][0])
        cos_out = _cos(h_norm, h_states[-1][0])
        stats.cos_to_input[i] += cos_inp
        stats.cos_to_output[i] += cos_out

    stats.total_tokens += 1
    return stats


def _to_tikz(data: TrajectoryStats, filename: str = "layer_stats.tex"):
    with open(filename, "w") as f:
        f.write("\\begin{tikzpicture}\n\\begin{axis}[\n")
        f.write("xlabel={Layer}, ylabel={Metric}, legend pos=outer north east]\n")

        f.write("\\addplot coordinates {")
        for i, val in enumerate(data.proj_positions):
            f.write(f"({i},{val}) ")
        f.write("}; \\addlegendentry{Projection position}\n")

        f.write("\\addplot coordinates {")
        for i, val in enumerate(data.cos_to_input):
            f.write(f"({i},{val}) ")
        f.write("}; \\addlegendentry{Cos. sim. to input}\n")

        f.write("\\addplot coordinates {")
        for i, val in enumerate(data.cos_to_output):
            f.write(f"({i},{val}) ")
        f.write("}; \\addlegendentry{Cos. sim. to output}\n")

        f.write("\\end{axis}\n\\end{tikzpicture}\n")

    print(f"Stats saved to {filename} (processed {data.total_tokens} tokens)")


def _process(example: dict, enc: tiktoken.Encoding):
    ids = enc.encode_ordinary(example["text"])  # encode_ordinary ignores any special tokens
    ids.append(enc.eot_token)  # append eot
    out = {"ids": ids, "len": len(ids)}
    return out


def get_batches(dataset_name: str, config_name: str, batch_size: int, n_batches: int):
    if dataset_name == "HuggingFaceFW/fineweb":
        PATH = "data/fineweb-edu"
        data = np.memmap(os.path.join(PATH, "val.bin"), dtype=np.uint16, mode="r")
        for _ in range(n_batches):
            ix = torch.randint(len(data) - BLOCK_SIZE, (batch_size,))
            x = torch.stack([torch.from_numpy((data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in ix])
            y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in ix])
            yield x, y

    else:  # load from hf
        dataset = load_dataset(dataset_name, config_name, streaming=True, cache_dir=".cache")["train"]
        enc = tiktoken.get_encoding("gpt2")
        process = partial(_process, enc=enc)

        buf: list[int] = []
        batches_yielded = 0

        for example_ in dataset:
            example = process(example_)
            buf.extend(example["ids"])

            # Build full batches of contiguous, non-overlapping blocks
            while len(buf) >= (BLOCK_SIZE + 1) * batch_size and batches_yielded < n_batches:
                x_list, y_list = [], []
                # carve out batch_size windows
                for b in range(batch_size):
                    start = b * BLOCK_SIZE
                    x_list.append(torch.tensor(buf[start : start + BLOCK_SIZE], dtype=torch.long))
                    y_list.append(torch.tensor(buf[start + 1 : start + 1 + BLOCK_SIZE], dtype=torch.long))
                # drop what we consumed (keep the trailing +1 already used as y offset)
                del buf[: batch_size * BLOCK_SIZE]

                x = torch.stack(x_list, dim=0)
                y = torch.stack(y_list, dim=0)
                yield x, y
                batches_yielded += 1

            if batches_yielded >= n_batches:
                return


# eval both loss and token accuracy
def evaluate_model(
    model: Union[ResidualGPT, GatedResidualGPT],
    dataset_name: str,
    config_name: str,
    device: str,
    trajectory: bool,
    batch_size: int = 8,
    n_batches: int = 100,
):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    if trajectory:
        n = model.config.n_layer
        stats = TrajectoryStats(
            proj_positions=torch.zeros(n),
            cos_to_input=torch.zeros(n),
            cos_to_output=torch.zeros(n),
            total_tokens=0,
        )

    pbar = tqdm(range(n_batches), desc="Evaluating")
    with torch.no_grad():
        for inputs_, targets_ in get_batches(dataset_name, config_name, batch_size, n_batches):
            inputs, targets = inputs_.to(device), targets_.to(device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
                if trajectory:
                    if isinstance(model, GatedResidualGPT):
                        outputs, loss, _gates, h_states = model.output_hidden(inputs, targets)
                    elif isinstance(model, ResidualGPT):
                        outputs, loss, h_states = model.output_hidden(inputs, targets)

                    stats = gen_trajectories(model, model.ln_f, stats, h_states)

                elif isinstance(model, GatedResidualGPT):
                    outputs, loss, _gates = model(inputs, targets)
                elif isinstance(model, ResidualGPT):
                    outputs, loss = model(inputs, targets)

            ntoks = targets.numel()
            total_loss += loss.item() * ntoks  # avg -> sum
            total_tokens += ntoks
            correct_tokens += (outputs.argmax(dim=-1) == targets).sum().item()
            pbar.update(1)
    pbar.close()

    if trajectory:
        stats.normalize()
        _to_tikz(stats)

    average_loss = total_loss / total_tokens
    token_accuracy = correct_tokens / total_tokens

    return average_loss, token_accuracy


def load_model(model_type: str, model_path: str, config: Config) -> Union[ResidualGPT, GatedResidualGPT]:
    # init model from config
    if model_type in {"residual", "standard"}:
        if model_type == "residual":
            config.model.skip_index = 0
            config.model.skip = "attn"
        model = ResidualGPT(config.model)
    elif model_type == "gated":
        model = GatedResidualGPT(config.model)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    # load weights
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GPT Model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="HuggingFaceFW/fineweb",
        help="Name of the dataset to use (default: HuggingFaceFW/fineweb)",
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["residual", "gated", "standard"],
        required=True,
        help="Type of the model",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run the evaluation on",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--n_batches",
        type=int,
        default=100,
        help="Number of batches to evaluate",
    )
    parser.add_argument(
        "--trajectory",
        action="store_true",
        help="Whether to perform trajectory analysis",
    )
    args = parser.parse_args()

    model = load_model(args.type, args.model_path, DEFAULT_CONFIG)

    model.to(args.device)

    if args.trajectory:
        args.batch_size = 1  # trajectory analysis only supports batch size 1

    # Evaluate model
    avg_loss, token_acc = evaluate_model(
        model,
        args.dataset_name,
        args.config_name,
        args.device,
        args.trajectory,
        args.batch_size,
        args.n_batches,
    )

    ppl = math.exp(avg_loss)

    print(f"Average Loss: {avg_loss:.4f}, Token Accuracy: {token_acc:.4f}, Perplexity: {ppl:.4f}")

# python eval.py --model_path path --dataset_name "HuggingFaceFW/fineweb"
# python eval.py --model_path path --dataset_name "Salesforce/wikitext" --config_name wikitext-103-raw-v1
# python eval.py --model_path path --dataset_name "cimec/lambada"
# python eval.py --model_path path --dataset_name "Skylion007/openwebtext"
