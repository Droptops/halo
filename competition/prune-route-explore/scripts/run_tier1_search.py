"""Live Tier-1 Tree-of-Thoughts BFS (Game of 24) and H4 Same-Weights DiffusionGemma runner.

Implements the exact control loop from Paper Section 3.5 across:
- A: Explorer direct (no search)
- U: Unpruned BFS search + exact-oracle shadow logging (yields k, f, ECE, T)
- B: Explorer self-judge pruning (3 votes sure/maybe/impossible)
- C0 / C1: Base vs Halo-trained Nemotron-3.5-Lightning single-token System-1 pruner
- E / F / G / H: Same-weights google/diffusiongemma-26B-A4B-it 2x2 (AR vs Diffusion x Unpruned vs Pruned)
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from prune_route_explore.calibration import (  # noqa: E402
    evaluate_h1,
    evaluate_h2,
    evaluate_h3,
    evaluate_h4,
    softmax_with_temperature,
    summarize_shadow_ledger,
)
from prune_route_explore.contracts import (  # noqa: E402
    OracleVerdict,
    Posture,
    PruneDecision,
    resolve_effective_decision,
)
from prune_route_explore.dataset_builder import format_game24_user_prompt  # noqa: E402
from prune_route_explore.game24 import (  # noqa: E402
    Game24Puzzle,
    apply_game24_step_and_check,
    build_game24_splits,
    format_fraction,
    load_game24_puzzles,
    serialize_game24_branch_state,
    verify_game24_expression,
)
from prune_route_explore.ledger import (  # noqa: E402
    QUESTION_REGISTRY,
    AppendOnlyLedger,
    build_ledger_record,
    require_valid_ledger,
)

STEP_LINE_RE = re.compile(
    r"(\(?-?\d+(?:/\d+|\.\d+)?\)?\s*[+\-*/]\s*\(?-?\d+(?:/\d+|\.\d+)?\)?\s*=\s*\(?-?\d+(?:/\d+|\.\d+)?\)?"
    r"(?:\s*\(left:\s*[^)]+\))?)"
)
EXPR_LINE_RE = re.compile(r"([0-9+\-*/()\s]+)=\s*24")


@dataclass
class GenerationResult:
    """Output of one explorer generation call with exact emitted tokens and denoising passes."""

    text: str
    emitted_tokens: int
    denoising_passes: int
    latency_ms: float


class NemotronPrunerClient:
    """Zero-prose single-token System-1 pruner backed by Nemotron-3.5-Lightning."""

    def __init__(
        self,
        model_path: str,
        *,
        name: str,
        temperature: float = 1.0,
        kill_threshold: float = 0.70,
        revision: str | None = None,
    ) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.name = name
        self.temperature = float(temperature)
        self.kill_threshold = float(kill_threshold)

        tok_kwargs: dict[str, Any] = {}
        model_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        if revision is not None:
            tok_kwargs["revision"] = revision
            model_kwargs["revision"] = revision

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kwargs)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = "<unk>" if "<unk>" in self.tokenizer.get_vocab() else self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        ids = [self.tokenizer.encode(t, add_special_tokens=False) for t in ("A", "B", "C")]
        if any(len(x) != 1 for x in ids):
            raise ValueError(f"Expected single-token IDs for A/B/C, got {ids!r}.")
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.abc_tensor = torch.tensor([ids[0][0], ids[1][0], ids[2][0]], dtype=torch.long, device=self.device)

    def score_batch(
        self,
        system_prompts: list[str],
        user_prompts: list[str],
    ) -> list[tuple[PruneDecision, dict[str, float], int, float]]:
        """Score a batch of branch states in one forward pass (0 generated prose tokens)."""
        import torch  # noqa: PLC0415

        if not user_prompts:
            return []
        rendered: list[str] = []
        for sp, up in zip(system_prompts, user_prompts, strict=True):
            msgs = [{"role": "system", "content": sp}, {"role": "user", "content": up}]
            try:
                text = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            rendered.append(str(text))

        enc = self.tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(self.device)

        with torch.inference_mode():
            t0 = time.perf_counter()
            out = self.model(**enc, use_cache=False)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logits = out.logits[:, -1, :].index_select(dim=-1, index=self.abc_tensor).float().cpu().numpy()

        probs = softmax_with_temperature(logits, self.temperature)
        lengths = enc["attention_mask"].sum(dim=-1).tolist()
        per_ms = elapsed_ms / len(rendered)

        results: list[tuple[PruneDecision, dict[str, float], int, float]] = []
        for row_probs, in_len in zip(probs, lengths, strict=True):
            p_keep, p_kill, p_unsure = float(row_probs[0]), float(row_probs[1]), float(row_probs[2])
            resolved = resolve_effective_decision(
                (p_keep, p_kill, p_unsure),
                self.kill_threshold,
                require_kill_argmax=False,
            )
            results.append(
                (
                    resolved.effective_decision,
                    {"KEEP": p_keep, "KILL": p_kill, "UNSURE": p_unsure},
                    int(in_len),
                    per_ms,
                )
            )
        return results


class ExplorerClient:
    """Generative Layer-3 explorer supporting standard AR LLMs and same-weights DiffusionGemma."""

    def __init__(
        self,
        model_path: str,
        *,
        decoding_mode: Literal["autoregressive", "diffusion"] = "autoregressive",
        revision: str | None = None,
    ) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer  # noqa: PLC0415

        self.model_path = model_path
        self.decoding_mode = decoding_mode
        self.is_diffusion_gemma = "diffusiongemma" in model_path.lower()

        kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        tok_kwargs: dict[str, Any] = {}
        if revision is not None:
            kwargs["revision"] = revision
            tok_kwargs["revision"] = revision

        if self.is_diffusion_gemma:
            from transformers import DiffusionGemmaForBlockDiffusion  # noqa: PLC0415

            self.processor = AutoProcessor.from_pretrained(model_path, **tok_kwargs)
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
            self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(model_path, **kwargs)
        else:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kwargs)
            self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)

        self.model.eval()
        self.device = next(self.model.parameters()).device
        self._gen_sig_params = set(inspect.signature(self.model.generate).parameters.keys())
        self._default_canvas_length = int(getattr(self.model.config, "canvas_length", 256))
        self._eos_ids = self._resolve_eos_ids()

    def set_decoding_mode(self, mode: Literal["autoregressive", "diffusion"]) -> None:
        """Switch decoding mode in place on the exact same loaded weights (H4)."""
        self.decoding_mode = mode

    def _resolve_eos_ids(self) -> set[int]:
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if isinstance(eos, int):
            return {eos}
        if isinstance(eos, (list, tuple)):
            return {int(x) for x in eos}
        return set()

    def _count_emitted_until_eos(self, token_ids: list[int]) -> int:
        """Count emitted tokens up to and including the first EOS token (Paper Section 7.6)."""
        for idx, tid in enumerate(token_ids, start=1):
            if tid in self._eos_ids:
                return idx
        return len(token_ids)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 160,
        seed: int = 42,
        temperature: float = 0.7,
    ) -> GenerationResult:
        """Generate one completion and measure exact emitted tokens, denoising passes, and wall-clock."""
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        msgs = [{"role": "user", "content": prompt}]
        if self.is_diffusion_gemma:
            inputs = self.processor.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
            prompt_len = int(inputs["input_ids"].shape[-1])
        else:
            try:
                text = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(str(text), return_tensors="pt").to(self.device)
            prompt_len = int(inputs["input_ids"].shape[-1])

        if self.is_diffusion_gemma and self.decoding_mode == "autoregressive":
            # Same-weights causal autoregressive decoding via DiffusionGemma's encoder + lm_head with KV cache.
            input_ids = inputs["input_ids"]
            generated_ids: list[int] = []
            cache = None
            forward_calls = 0
            with torch.inference_mode():
                t0 = time.perf_counter()
                curr_ids = input_ids
                for _ in range(max_new_tokens):
                    if cache is None:
                        enc_out = self.model.model.encoder(input_ids=curr_ids, use_cache=True)
                    else:
                        enc_out = self.model.model.encoder(input_ids=curr_ids[:, -1:], cache=cache, use_cache=True)
                    forward_calls += 1
                    cache = getattr(enc_out, "cache", None) or getattr(enc_out, "past_key_values", None)
                    hidden = enc_out.last_hidden_state[:, -1, :]
                    logits = self.model.lm_head(hidden).float()
                    softcap = getattr(self.model, "final_logit_softcapping", None)
                    if softcap is not None:
                        logits = torch.tanh(logits / softcap) * softcap
                    if temperature > 0.0:
                        probs = torch.softmax(logits / temperature, dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1)
                    else:
                        next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                    tid = int(next_tok.item())
                    generated_ids.append(tid)
                    curr_ids = torch.cat([curr_ids, next_tok], dim=-1)
                    if tid in self._eos_ids:
                        break
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            emitted = len(generated_ids)
            decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            if "<channel|>" in decoded:
                decoded = decoded.split("<channel|>", 1)[-1].strip()
            return GenerationResult(
                text=decoded,
                emitted_tokens=emitted,
                denoising_passes=forward_calls,
                latency_ms=elapsed_ms,
            )

        forward_calls = 0
        orig_forward = self.model.forward

        def _counting_forward(*args: Any, **kwargs: Any) -> Any:
            nonlocal forward_calls
            forward_calls += 1
            return orig_forward(*args, **kwargs)

        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if self.is_diffusion_gemma:
            gen_kwargs["return_dict_in_generate"] = True
            gen_kwargs["disable_compile"] = True
            self.model.config.canvas_length = self._default_canvas_length
            gen_kwargs["max_denoising_steps"] = 48
            gen_kwargs["max_new_tokens"] = max(self._default_canvas_length, max_new_tokens)
        else:
            gen_kwargs["do_sample"] = temperature > 0.0
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95

        self.model.forward = _counting_forward  # type: ignore[method-assign]
        try:
            with torch.inference_mode():
                t0 = time.perf_counter()
                out = self.model.generate(**inputs, **gen_kwargs)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            self.model.forward = orig_forward  # type: ignore[method-assign]

        sequences = out.sequences if hasattr(out, "sequences") else out
        new_ids = sequences[0][prompt_len:].tolist()
        emitted = self._count_emitted_until_eos(new_ids)
        trimmed_ids = new_ids[:emitted]
        decoded = self.tokenizer.decode(trimmed_ids, skip_special_tokens=True)
        if "<channel|>" in decoded:
            decoded = decoded.split("<channel|>", 1)[-1].strip()
        return GenerationResult(
            text=decoded,
            emitted_tokens=emitted,
            denoising_passes=forward_calls,
            latency_ms=elapsed_ms,
        )


def parse_proposed_steps(raw_text: str) -> list[str]:
    """Extract unique candidate Game of 24 step strings from explorer output."""
    steps: list[str] = []
    seen: set[str] = set()
    for line in raw_text.splitlines():
        match = STEP_LINE_RE.search(line)
        if match is not None:
            cleaned = " ".join(match.group(1).strip().split())
            if cleaned not in seen:
                seen.add(cleaned)
                steps.append(cleaned)
    return steps


def _propose_prompt(remaining: tuple[Fraction, ...]) -> str:
    nums = " ".join(format_fraction(x) for x in remaining)
    return (
        f"Game of 24. Current remaining numbers: {nums}\n"
        f"Propose up to 6 distinct valid single arithmetic steps combining two of these numbers "
        f"to move toward 24. Replace the two used numbers with the result inside (left: ...).\n"
        f"Example for '4 5 6 10':\n"
        f"10 - 6 = 4 (left: 4 4 5)\n"
        f"6 - 4 = 2 (left: 2 5 10)\n"
        f"Output ONLY the candidate step lines for '{nums}', no extra commentary."
    )


def _direct_solve_prompt(puzzle: Game24Puzzle) -> str:
    return (
        f"Solve Game of 24 using each of the 4 numbers exactly once with +, -, *, /: {puzzle.raw_puzzle}\n"
        f"Show brief steps and end with a final line in the exact form: Answer: <expression> = 24"
    )


def _self_judge_prompt(remaining: tuple[Fraction, ...]) -> str:
    nums = " ".join(format_fraction(x) for x in remaining)
    return (
        f"Evaluate if the numbers ({nums}) can reach 24 using +, -, *, /.\n"
        f"Respond with exactly one word on the last line: sure, maybe, or impossible."
    )


def run_game24_condition(
    *,
    condition: str,
    puzzles: list[Game24Puzzle],
    explorer: ExplorerClient,
    pruner: NemotronPrunerClient | None,
    shadow_pruners: list[NemotronPrunerClient],
    ledger: AppendOnlyLedger,
    seed: int,
    token_budget: int = 4096,
    breadth: int = 5,
) -> dict[str, Any]:
    """Run one Tier-1 Game of 24 experimental condition across puzzles with full DICE ledgering."""
    q_spec = QUESTION_REGISTRY["tier1_game24_viability_v1"]
    run_id = f"tier1_g24_{condition}_s{seed}"
    puzzle_results: list[dict[str, Any]] = []

    for puzzle in puzzles:
        t_start = time.perf_counter()
        total_explorer_tokens = 0
        total_denoising_passes = 0
        total_pruner_calls = 0
        total_pruner_latency_ms = 0.0
        solved = False

        if condition == "A":
            gen = explorer.generate(_direct_solve_prompt(puzzle), max_new_tokens=256, seed=seed)
            total_explorer_tokens += gen.emitted_tokens
            total_denoising_passes += gen.denoising_passes
            for line in reversed(gen.text.splitlines()):
                cand = line.strip()
                if "answer:" in cand.lower():
                    cand = cand.split(":", 1)[-1].strip()
                if verify_game24_expression(puzzle.numbers, cand):
                    solved = True
                    break
                m = EXPR_LINE_RE.search(cand)
                if m is not None and verify_game24_expression(puzzle.numbers, m.group(1)):
                    solved = True
                    break
        else:
            # Breadth-first search (depth 3, breadth <= 5) matching Tree of Thoughts.
            frontier: list[tuple[str | None, list[str], tuple[Fraction, ...]]] = [
                (None, [], puzzle.initial_fractions())
            ]
            branch_counter = 0

            for depth in range(1, 4):
                if not frontier or total_explorer_tokens >= token_budget or solved:
                    break
                next_candidates: list[tuple[float, str, list[str], tuple[Fraction, ...]]] = []

                for parent_bid, hist, curr_rem in frontier:
                    if total_explorer_tokens >= token_budget or solved:
                        break
                    gen = explorer.generate(_propose_prompt(curr_rem), max_new_tokens=160, seed=seed + depth * 17 + branch_counter)
                    total_explorer_tokens += gen.emitted_tokens
                    total_denoising_passes += gen.denoising_passes
                    proposed = parse_proposed_steps(gen.text)[:6]
                    if not proposed:
                        continue

                    # Build canonical prompts and exact oracle labels for every proposed branch.
                    user_prompts: list[str] = []
                    sys_prompts: list[str] = []
                    meta_items: list[tuple[str, dict[str, object], OracleVerdict, tuple[Fraction, ...]]] = []
                    for step_str in proposed:
                        oracle = apply_game24_step_and_check(curr_rem, step_str)
                        state_payload = serialize_game24_branch_state(
                            puzzle,
                            history_steps=hist,
                            remaining_numbers=curr_rem,
                            candidate_step=step_str,
                        )
                        sys_prompts.append(q_spec.prompt_template)
                        user_prompts.append(
                            format_game24_user_prompt(
                                puzzle,
                                history_steps=hist,
                                remaining_before_step=curr_rem,
                                candidate_step=step_str,
                            )
                        )
                        meta_items.append((step_str, state_payload, oracle.verdict, oracle.remaining))

                    # Score with active pruner (if any), self-judge (condition B), or shadow pruners (condition U).
                    if condition == "B":
                        scored: list[tuple[PruneDecision, dict[str, float], int, float]] = []
                        for _, _, _, next_rem in meta_items:
                            votes = {"sure": 0, "maybe": 0, "impossible": 0}
                            vote_lat = 0.0
                            for v_i in range(3):
                                j_gen = explorer.generate(
                                    _self_judge_prompt(next_rem),
                                    max_new_tokens=16,
                                    seed=seed + branch_counter * 10 + v_i,
                                    temperature=0.7,
                                )
                                total_explorer_tokens += j_gen.emitted_tokens
                                total_denoising_passes += j_gen.denoising_passes
                                vote_lat += j_gen.latency_ms
                                last_tok = j_gen.text.strip().lower().split()[-1] if j_gen.text.strip() else "maybe"
                                if "impossible" in last_tok:
                                    votes["impossible"] += 1
                                elif "sure" in last_tok:
                                    votes["sure"] += 1
                                else:
                                    votes["maybe"] += 1
                            p_kill = votes["impossible"] / 3.0
                            p_keep = votes["sure"] / 3.0
                            p_unsure = max(0.0, 1.0 - p_kill - p_keep)
                            dec = (
                                PruneDecision.KILL
                                if p_kill >= 0.66
                                else (PruneDecision.KEEP if p_keep >= p_unsure else PruneDecision.UNSURE)
                            )
                            scored.append((dec, {"KEEP": p_keep, "KILL": p_kill, "UNSURE": p_unsure}, 0, vote_lat))
                        active_pruner_name = "self_judge"
                        active_tau = 0.66
                    elif pruner is not None:
                        scored = pruner.score_batch(sys_prompts, user_prompts)
                        total_pruner_calls += len(scored)
                        total_pruner_latency_ms += sum(x[3] for x in scored)
                        active_pruner_name = pruner.name
                        active_tau = pruner.kill_threshold
                    else:
                        # Unpruned condition (U / E / G): keep all branches, run shadow pruners if attached.
                        scored = [
                            (PruneDecision.KEEP, {"KEEP": 1.0, "KILL": 0.0, "UNSURE": 0.0}, 0, 0.0)
                            for _ in meta_items
                        ]
                        active_pruner_name = "unpruned"
                        active_tau = 1.01
                        for sp_client in shadow_pruners:
                            sp_scores = sp_client.score_batch(sys_prompts, user_prompts)
                            for s_idx, ((_step_str, state_payload, verdict, _), (s_dec, s_probs, s_in, s_lat)) in enumerate(
                                zip(meta_items, sp_scores, strict=True)
                            ):
                                shadow_bid = f"{puzzle.puzzle_id}_d{depth}_b{branch_counter}_{s_idx}_sh_{sp_client.name}"
                                ledger.append(
                                    build_ledger_record(
                                        run_id=f"{run_id}_shadow_{sp_client.name}",
                                        condition=condition,
                                        task="game24",
                                        split="test",
                                        puzzle_id=puzzle.puzzle_id,
                                        seed=seed,
                                        branch_id=shadow_bid,
                                        parent_id=None,
                                        depth=depth,
                                        state_payload=state_payload,
                                        question_id=q_spec.question_id,
                                        pruner_name=sp_client.name,
                                        decision=s_dec,
                                        probs=s_probs,
                                        kill_threshold=sp_client.kill_threshold,
                                        posture=Posture.ADVISE,
                                        engine=explorer.decoding_mode,
                                        shadow_mode=True,
                                        pruner_input_tokens=s_in,
                                        pruner_latency_ms=s_lat,
                                        outcome="shadow_logged",
                                        oracle_label=verdict,
                                        subtree_tokens=gen.emitted_tokens,
                                    )
                                )

                    for (step_str, state_payload, verdict, next_rem), (dec, probs, p_in, p_lat) in zip(
                        meta_items, scored, strict=True
                    ):
                        branch_counter += 1
                        bid = f"{puzzle.puzzle_id}_d{depth}_b{branch_counter}"
                        killed = (pruner is not None or condition == "B") and dec == PruneDecision.KILL and probs["KILL"] >= active_tau

                        if verdict == OracleVerdict.SOLVED and not killed:
                            solved = True
                            outcome = "solved"
                        elif killed:
                            outcome = "killed"
                        else:
                            outcome = "expanded"

                        ledger.append(
                            build_ledger_record(
                                run_id=run_id,
                                condition=condition,
                                task="game24",
                                split="test",
                                puzzle_id=puzzle.puzzle_id,
                                seed=seed,
                                branch_id=bid,
                                parent_id=parent_bid,
                                depth=depth,
                                state_payload=state_payload,
                                question_id=q_spec.question_id,
                                pruner_name=active_pruner_name,
                                decision=dec,
                                probs=probs,
                                kill_threshold=active_tau,
                                posture=Posture.STOP if killed else Posture.ADVISE,
                                engine=explorer.decoding_mode,
                                shadow_mode=(pruner is None and condition != "B"),
                                explorer_tokens=gen.emitted_tokens // max(1, len(meta_items)),
                                pruner_input_tokens=p_in,
                                pruner_latency_ms=p_lat,
                                explorer_latency_ms=gen.latency_ms / max(1, len(meta_items)),
                                denoising_passes=gen.denoising_passes,
                                outcome=outcome,
                                oracle_label=verdict,
                            )
                        )

                        if not killed and verdict != OracleVerdict.SOLVED and len(next_rem) > 1:
                            next_candidates.append((probs["KEEP"], bid, [*hist, step_str], next_rem))

                next_candidates.sort(key=lambda item: item[0], reverse=True)
                frontier = [(bid, h, rem) for _, bid, h, rem in next_candidates[:breadth]]

        wall_s = time.perf_counter() - t_start
        puzzle_results.append(
            {
                "puzzle_id": puzzle.puzzle_id,
                "solved": solved,
                "explorer_tokens": total_explorer_tokens,
                "denoising_passes": total_denoising_passes,
                "pruner_calls": total_pruner_calls,
                "pruner_latency_ms": total_pruner_latency_ms,
                "wall_seconds": wall_s,
            }
        )

    n_solved = sum(1 for r in puzzle_results if r["solved"])
    total_toks = sum(int(r["explorer_tokens"]) for r in puzzle_results)
    solve_rate = n_solved / max(1, len(puzzle_results))
    tokens_per_solve = (total_toks / n_solved) if n_solved > 0 else None
    return {
        "condition": condition,
        "seed": seed,
        "n_puzzles": len(puzzle_results),
        "n_solved": n_solved,
        "solve_rate": solve_rate,
        "total_explorer_tokens": total_toks,
        "tokens_per_solve": tokens_per_solve,
        "mean_tokens_per_puzzle": total_toks / max(1, len(puzzle_results)),
        "mean_wall_seconds": float(np.mean([r["wall_seconds"] for r in puzzle_results])),
        "mean_denoising_passes": float(np.mean([r["denoising_passes"] for r in puzzle_results])),
        "per_puzzle": puzzle_results,
    }


def main() -> None:
    """Run live Tier-1 BFS and/or H4 same-weights DiffusionGemma 2x2 search experiments."""
    parser = argparse.ArgumentParser(description="Run live Prune, Route, Explore Tier-1 and H4 experiments.")
    parser.add_argument("--explorer-model", required=True, help="HF ID or local path for explorer.")
    parser.add_argument("--explorer-revision", default=None)
    parser.add_argument(
        "--decoding-mode",
        choices=["autoregressive", "diffusion"],
        default="autoregressive",
    )
    parser.add_argument("--condition", default=None, help="Single condition (A, U, B, C0, C1, E, F, G, H).")
    parser.add_argument(
        "--suite",
        choices=["single", "h4_2x2"],
        default="single",
        help="Run a single condition or the full same-weights H4 2x2 + A/B suite in one model load.",
    )
    parser.add_argument("--pruner-model", default=None, help="Active pruner model path (for C0, C1, F, H).")
    parser.add_argument("--pruner-name", default="nemotron_grpo_c1")
    parser.add_argument("--pruner-temperature", type=float, default=1.5944073)
    parser.add_argument("--kill-threshold", type=float, default=0.5920261)
    parser.add_argument("--start-index", type=int, default=0, help="Start offset into ToT test puzzles (0..99).")
    parser.add_argument("--max-puzzles", type=int, default=20, help="Number of ToT test puzzles (up to 100).")
    parser.add_argument(
        "--conditions",
        default=None,
        help="Optional comma-separated subset of H4 suite conditions to run (e.g. 'A,E,F,G,H').",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = build_game24_splits(load_game24_puzzles())
    test_puzzles = list(splits.test[args.start_index : args.start_index + args.max_puzzles])

    explorer = ExplorerClient(
        args.explorer_model,
        decoding_mode=args.decoding_mode,
        revision=args.explorer_revision,
    )
    pruner = (
        NemotronPrunerClient(
            args.pruner_model,
            name=args.pruner_name,
            temperature=args.pruner_temperature,
            kill_threshold=args.kill_threshold,
        )
        if args.pruner_model is not None
        else None
    )

    if args.suite == "single":
        cond = args.condition or "U"
        ledger_path = args.output_dir / f"search_ledger_{cond}_s{args.seed}.jsonl"
        if ledger_path.exists():
            ledger_path.unlink()
        ledger = AppendOnlyLedger(ledger_path)
        summary = run_game24_condition(
            condition=cond,
            puzzles=test_puzzles,
            explorer=explorer,
            pruner=pruner,
            shadow_pruners=[],
            ledger=ledger,
            seed=args.seed,
            token_budget=args.token_budget,
        )
        require_valid_ledger(ledger.read_all())
        summary["ledger_path"] = str(ledger_path)
        summary["explorer_model"] = args.explorer_model
        summary["decoding_mode"] = args.decoding_mode
        summary["pruner_model"] = args.pruner_model

        out_json = args.output_dir / f"search_summary_{cond}_s{args.seed}.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps({k: v for k, v in summary.items() if k != "per_puzzle"}, indent=2) + "\n")
        return

    # Full same-weights H4 2x2 + Direct (A) + Self-Judge (B) suite in ONE GPU load!
    if pruner is None:
        raise ValueError("--suite h4_2x2 requires --pruner-model.")

    suite_plan: list[tuple[str, Literal["autoregressive", "diffusion"], NemotronPrunerClient | None, list[NemotronPrunerClient]]] = [
        ("A", "autoregressive", None, []),
        ("E", "autoregressive", None, [pruner]),
        ("F", "autoregressive", pruner, []),
        ("G", "diffusion", None, [pruner]),
        ("H", "diffusion", pruner, []),
        ("B", "autoregressive", None, []),
    ]
    if args.conditions:
        allowed_conds = {c.strip() for c in args.conditions.split(",") if c.strip()}
        suite_plan = [item for item in suite_plan if item[0] in allowed_conds]
    results_by_cond: dict[str, dict[str, Any]] = {}
    shadow_summaries: dict[str, dict[str, Any]] = {}

    for cond, mode, active_pruner, shadows in suite_plan:
        explorer.set_decoding_mode(mode)
        ledger_path = args.output_dir / f"h4_ledger_{cond}_s{args.seed}.jsonl"
        if ledger_path.exists():
            ledger_path.unlink()
        ledger = AppendOnlyLedger(ledger_path)
        res = run_game24_condition(
            condition=cond,
            puzzles=test_puzzles,
            explorer=explorer,
            pruner=active_pruner,
            shadow_pruners=shadows,
            ledger=ledger,
            seed=args.seed,
            token_budget=args.token_budget,
        )
        all_recs = ledger.read_all()
        require_valid_ledger(all_recs)
        res["ledger_path"] = str(ledger_path)
        res["decoding_mode"] = mode
        results_by_cond[cond] = res

        # Extract live shadow calibration summaries on E, G, and self-judge B!
        if cond in ("E", "G"):
            sh_recs = [r for r in all_recs if r.pruner_name == pruner.name]
            if sh_recs:
                sh = summarize_shadow_ledger(sh_recs, kill_threshold=pruner.kill_threshold, require_kill_decision=False)
                shadow_summaries[f"{cond}_shadow_{pruner.name}"] = {
                    "n_decisions": sh.n_decisions,
                    "n_would_kill": sh.n_would_kill,
                    "kill_share_k": sh.kill_share_k,
                    "false_kill_rate_f": sh.false_kill_rate_f,
                    "mean_killed_subtree_tokens_t": sh.mean_killed_subtree_tokens_t,
                    "ece": sh.kill_calibration.ece,
                    "brier_score": sh.kill_calibration.brier_score,
                }
        elif cond == "B":
            sj_recs = [r for r in all_recs if r.pruner_name == "self_judge"]
            if sj_recs:
                sh = summarize_shadow_ledger(sj_recs, kill_threshold=0.66, require_kill_decision=False)
                shadow_summaries["B_self_judge"] = {
                    "n_decisions": sh.n_decisions,
                    "n_would_kill": sh.n_would_kill,
                    "kill_share_k": sh.kill_share_k,
                    "false_kill_rate_f": sh.false_kill_rate_f,
                    "mean_killed_subtree_tokens_t": sh.mean_killed_subtree_tokens_t,
                    "ece": sh.kill_calibration.ece,
                    "brier_score": sh.kill_calibration.brier_score,
                }

        # Persist incrementally after every condition so partial results are never lost.
        cond_json = args.output_dir / f"h4_summary_{cond}_s{args.seed}.json"
        cond_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(
            f"[DONE {cond} ({mode})] solve_rate={res['solve_rate']:.3f} "
            f"mean_tok={res['mean_tokens_per_puzzle']:.1f} "
            f"wall_s={res['mean_wall_seconds']:.2f} "
            f"passes={res['mean_denoising_passes']:.1f}\n"
        )
        sys.stdout.flush()

    hypotheses = summarize_hypotheses_from_summaries(
        cond_a=results_by_cond.get("A"),
        cond_u=results_by_cond.get("E"),
        cond_c1=results_by_cond.get("F"),
        cond_g=results_by_cond.get("G"),
        cond_h=results_by_cond.get("H"),
    )
    if f"E_shadow_{pruner.name}" in shadow_summaries and "B_self_judge" in shadow_summaries:
        h3_live = evaluate_h3(
            trained_pruner_ece=shadow_summaries[f"E_shadow_{pruner.name}"]["ece"],
            base_pruner_ece=0.142614,  # Base C0 Game-of-24 ECE from committed eval_nemotron_base_c0_seed42.json
            self_judge_ece=shadow_summaries["B_self_judge"]["ece"],
        )
        hypotheses["H3_live_search"] = {"status": h3_live.status, "summary": h3_live.summary, "metrics": h3_live.metrics}

    suite_report = {
        "explorer_model": args.explorer_model,
        "explorer_revision": args.explorer_revision,
        "pruner_model": args.pruner_model,
        "pruner_name": args.pruner_name,
        "pruner_temperature": args.pruner_temperature,
        "kill_threshold": args.kill_threshold,
        "n_puzzles": len(test_puzzles),
        "seed": args.seed,
        "conditions": {
            c: {k: v for k, v in d.items() if k != "per_puzzle"} for c, d in results_by_cond.items()
        },
        "shadow_calibration": shadow_summaries,
        "hypotheses": hypotheses,
    }
    report_path = args.output_dir / f"h4_suite_report_s{args.seed}.json"
    report_path.write_text(json.dumps(suite_report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(suite_report, indent=2) + "\n")


def summarize_hypotheses_from_summaries(
    *,
    cond_a: dict[str, Any] | None = None,
    cond_u: dict[str, Any] | None = None,
    cond_c1: dict[str, Any] | None = None,
    cond_g: dict[str, Any] | None = None,
    cond_h: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pre-registered H1, H2, and H4 verdicts from committed search summary JSONs."""
    out: dict[str, Any] = {}
    if cond_a and cond_u and cond_c1:
        a_toks = [float(p["explorer_tokens"]) for p in cond_a["per_puzzle"]]
        u_toks = [float(p["explorer_tokens"]) for p in cond_u["per_puzzle"]]
        c_toks = [float(p["explorer_tokens"]) for p in cond_c1["per_puzzle"]]
        h1 = evaluate_h1(
            direct_tokens_per_solve=a_toks,
            unpruned_tokens_per_solve=u_toks,
            pruned_tokens_per_solve=c_toks,
        )
        h2 = evaluate_h2(
            baseline_solve_rate=float(cond_u["solve_rate"]),
            pruned_solve_rate=float(cond_c1["solve_rate"]),
        )
        out["H1"] = {"status": h1.status, "summary": h1.summary, "metrics": h1.metrics}
        out["H2"] = {"status": h2.status, "summary": h2.summary, "metrics": h2.metrics}
    if cond_g and cond_h:
        g_toks = [float(p["explorer_tokens"]) for p in cond_g["per_puzzle"]]
        h_toks = [float(p["explorer_tokens"]) for p in cond_h["per_puzzle"]]
        h4 = evaluate_h4(diffusion_unpruned_tokens=g_toks, diffusion_pruned_tokens=h_toks)
        out["H4"] = {"status": h4.status, "summary": h4.summary, "metrics": h4.metrics}
    return out


if __name__ == "__main__":
    main()
