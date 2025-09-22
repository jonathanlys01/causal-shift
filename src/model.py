"""
Implementation of Residual GPT model based on:
1) The Residual Network
2) Original GPT-2 implementation
"""

import math

import idr_torch
import torch
from flash_attn import flash_attn_qkvpacked_func
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from config import GPTConfig


#################################################################################
#                                  Layers                                       #
#################################################################################


class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False"""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor):
        x, gates = x.chunk(2, dim=-1)
        return F.gelu(gates) * x


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        """MLP module with 2 linear layers and a GELU activation in between"""
        super().__init__()

        hidden_dim = 4 * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, 2 * hidden_dim if config.use_geglu else hidden_dim, bias=config.bias)
        self.act = GEGLU() if config.use_geglu else nn.GELU()
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        self.forward = self.flash_kernel if config.use_flash_attention else self.sdpa_kernel

        self.config = config

    def sdpa_kernel(self, x: torch.Tensor):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)

        # efficient attention using Flash Attention CUDA kernels
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

    def flash_kernel(self, x: torch.Tensor):
        B, T, D = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        qkv = self.c_attn(x).view(B, T, 3, self.n_head, D // self.n_head)

        y: torch.Tensor = flash_attn_qkvpacked_func(
            qkv,
            causal=True,
            dropout_p=self.dropout if self.training else 0,
        )

        y = y.contiguous().view(B, T, D)
        # output projection
        y = self.resid_dropout(self.c_proj(y))

        return y


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class SkipBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

        self.skip = config.skip

    def forward(self, x):
        x = x * 0.5 + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GatedBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, gate):
        y = gate * x + self.attn(self.ln_1(x))  # gate the residual
        out = y + self.mlp(self.ln_2(y))
        return out


class GateRouter(nn.Module):
    """A simple 2-layer MLP to produce the gating weights for each block, per token"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd),
            nn.ReLU(),
            nn.Linear(config.n_embd, config.n_layer),
            nn.Softmax(dim=-1),
        )

    def _gumbel_softmax_sample(self, logits, temperature, hard):
        u = torch.rand_like(logits).clamp(min=1e-6, max=1 - 1e-6)
        gumbel_noise = -torch.log(-torch.log(u))
        y = F.softmax((logits + gumbel_noise) / temperature, dim=-1)
        if hard:
            y_hard = torch.zeros_like(y)
            y_hard.scatter_(1, y.argmax(dim=-1, keepdim=True), 1.0)
            y = (y_hard - y).detach() + y  # STE trick
        return y

    def forward(self, x: torch.Tensor, temperature=1.0, hard=True):
        logits = self.router(x)  # (B, T, n_layer)
        return self._gumbel_softmax_sample(logits, temperature, hard)  # (B, T, n_layer)


class TransformerBackbone(nn.Module):
    """The Transformer backbone with Residual architecture"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        block_list = []

        assert config.skip_index < config.n_layer, "skip_index must be less than n_layer"

        if config.skip_index >= 0:
            block_list = [SkipBlock(config) if i == config.skip_index else Block(config) for i in range(config.n_layer)]
        else:
            block_list = [Block(config) for _ in range(config.n_layer)]

        self.blocks = nn.ModuleList(block_list)

    def forward(self, x: torch.Tensor):
        for block in self.blocks:
            x = block(x)
        return x

    def output_hidden(self, x: torch.Tensor):
        hidden_states = []
        for block in self.blocks:
            x = block(x)
            hidden_states.append(x.clone().detach())
        return x, hidden_states


#################################################################################
#                                   Model                                       #
#################################################################################


class ResidualGPT(nn.Module):
    """GPT Language Model with Loop-Residual architecture"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.print(
            f"\033[94mSkipping layer {config.skip_index}\033[0m",
        )

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.transformer = TransformerBackbone(config)

        if config.use_flash_attention:
            self.print("Using Flash Attention")
        else:
            self.print("Using SDPA Attention")

        # Final block
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)
        # LM head
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight tying: input and output embeddings share weights
        self.wte.weight = self.lm_head.weight  # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # report number of parameters
        self.print("number of parameters (includ-embed): %.2fM" % (self.get_num_params(non_embedding=False) / 1e6,))
        self.print("number of parameters (non-embedding): %.2fM" % (self.get_num_params(non_embedding=True) / 1e6,))

    def print(self, s):
        # only self.print on rank 0
        if idr_torch.rank == 0:
            print(s)

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _forward(self, idx: torch.Tensor):
        """forward pass of the model, but without the lm_head"""
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # shape (t)

        # Embedding
        tok_emb = self.wte(idx)  # token embeddings of shape (b, t, n_embd)
        pos_emb = self.wpe(pos)  # position embeddings of shape (t, n_embd)
        x = self.drop(tok_emb + pos_emb)

        # Backbone
        x = self.transformer(x)

        # final layer norm
        x = self.ln_f(x)
        return x

    def forward_gen(self, idx):
        # inference-time mini-optimization: only forward the lm_head on the very last position
        x = self._forward(idx)
        logits = self.lm_head(x[:, [-1], :])  # note: using list [-1] to preserve the time dim
        loss = None

        return logits, loss

    def forward(self, idx, targets):
        x = self._forward(idx)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    def output_hidden(self, idx, targets):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # shape (t)

        # Embedding
        tok_emb = self.wte(idx)  # token embeddings of shape (b, t, n_embd)
        pos_emb = self.wpe(pos)  # position embeddings of shape (t, n_embd)
        x = self.drop(tok_emb + pos_emb)

        # Backbone
        x, hidden_states = self.transformer.output_hidden(x)

        # final layer norm
        x = self.ln_f(x)
        hidden_states += [x]
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss, hidden_states

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.wpe.weight = nn.Parameter(self.wpe.weight[:block_size])
        for block in self.transformer.blocks:
            if hasattr(block.attn, "bias"):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    def configure_optimizers(self, weight_decay, learning_rate, betas):
        # start with all of the candidate parameters
        param_dict = dict(self.named_parameters())
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        self.print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        self.print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=True)

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt, n=None):
        """estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS"""
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311

        N = n if n is not None else self.get_num_params()
        cfg = self.config
        H, Q, T = cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        # L is the number of forward passes through the transformer blocks
        L = cfg.n_layer
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0 / dt)  # per second
        flops_promised = 312e12  # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
